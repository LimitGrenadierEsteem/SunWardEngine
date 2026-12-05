//! Immutable, borrowed submission metadata. The graph is advisory:
//! guest content, descriptor ownership, and GPU writes still require the
//! original submission lock and the existing runtime hazard checks.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResourceGenerationToken {
    list_identity: usize,
    list_epoch: u64,
    mapping: (u64, u64),
}
impl ResourceGenerationToken {
    fn capture(list: &HostList, mapping: (u64, u64)) -> Self {
        Self {
            list_identity: std::ptr::from_ref(list) as usize,
            list_epoch: list.epoch(),
            mapping,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccessKind {
    Read,
    Write,
}
#[derive(Clone, Copy, Debug)]
struct Access {
    start: usize,
    end: usize,
    kind: AccessKind,
}
impl Access {
    fn new(start: usize, len: usize, kind: AccessKind) -> Option<Self> {
        (len != 0).then_some(Self {
            start,
            end: start.checked_add(len)?,
            kind,
        })
    }
    fn conflicts(self, other: Self) -> bool {
        self.start < other.end
            && other.start < self.end
            && (self.kind == AccessKind::Write || other.kind == AccessKind::Write)
    }
}
#[derive(Default)]
struct Node {
    accesses: Vec<Access>,
    opaque: bool,
}
impl Node {
    fn add(&mut self, start: usize, len: usize, kind: AccessKind) {
        if len == 0 {
            return;
        }
        if let Some(access) = Access::new(start, len, kind) {
            self.accesses.push(access);
        } else {
            self.opaque = true;
        }
    }
    fn conflicts(&self, other: &Self) -> bool {
        self.opaque
            || other.opaque
            || self
                .accesses
                .iter()
                .any(|a| other.accesses.iter().any(|b| a.conflicts(*b)))
    }
}
struct SubmissionDependencyGraph {
    edges: Vec<(usize, usize)>,
    explicit_edges: usize,
}
impl SubmissionDependencyGraph {
    fn build(nodes: &[Node]) -> Self {
        let mut edges = Vec::new();
        let mut explicit_edges = 0;
        for (j, b) in nodes.iter().enumerate() {
            for (i, a) in nodes[..j].iter().enumerate() {
                if a.accesses
                    .iter()
                    .any(|x| b.accesses.iter().any(|y| x.conflicts(*y)))
                {
                    explicit_edges += 1;
                }
                if a.conflicts(b) {
                    edges.push((i, j));
                }
            }
        }
        Self {
            edges,
            explicit_edges,
        }
    }
}

/// Opt-in bounded observation only. The borrowed lists remain owned by the
/// caller; no pointer from this packet is dereferenced after the call.
pub(super) struct SubmissionPacket {
    tokens: Vec<ResourceGenerationToken>,
    graph: SubmissionDependencyGraph,
    mapping: (u64, u64),
    opaque_nodes: usize,
}
impl SubmissionPacket {
    pub(super) fn capture(runs: &[&HostList]) -> Option<Self> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| {
            std::env::var_os("SCARLETT_SUBMISSION_PACKET_AUDIT").is_some_and(|v| v == "1")
        }) {
            return None;
        }
        // Keep observational overhead bounded. Never infer independence for
        // truncated graphs, or use advisory results to reorder GPU commands.
        if runs.len() > 64 {
            return None;
        }
        let mapping = crate::watch::mapping_generation();
        let mut nodes = Vec::with_capacity(runs.len());
        let mut tokens = Vec::with_capacity(runs.len());
        let mut budget = 256usize;
        for &list in runs {
            tokens.push(ResourceGenerationToken::capture(list, mapping));
            let mut node = Node::default();
            let deferred = list.deferred();
            if deferred.copies.len() > budget {
                return None;
            }
            budget -= deferred.copies.len();
            // The GPU execution itself can contain unobserved bindless writes.
            // Mark it opaque; explicit ranges are useful only for diagnostics.
            node.opaque = true;
            for step in &deferred.copies {
                match step {
                    Step::Copy(dst, src, len) => {
                        node.add(*src, *len, AccessKind::Read);
                        node.add(*dst, *len, AccessKind::Write);
                    }
                    Step::Fill(_, src, len, _) => node.add(*src, *len, AccessKind::Read),
                    Step::Texture(staging, ..) => {
                        let (at, len) = staging.memory();
                        node.add(at, len, AccessKind::Read);
                    }
                    Step::Plane((at, len), _) => node.add(*at, *len, AccessKind::Read),
                    Step::Refresh(_, at, len) => node.add(*at, *len, AccessKind::Read),
                    Step::Placed(p) => {
                        node.add(p.src, p.len, AccessKind::Read);
                        node.add(p.dst, p.len, AccessKind::Write);
                    }
                    Step::Run(_) | Step::Host(..) | Step::GpuWrite(..) => node.opaque = true,
                }
            }
            nodes.push(node);
        }
        let opaque_nodes = nodes.iter().filter(|n| n.opaque).count();
        Some(Self {
            tokens,
            graph: SubmissionDependencyGraph::build(&nodes),
            mapping,
            opaque_nodes,
        })
    }

    pub(super) fn observe(&self, runs: &[&HostList], stage: &'static str) {
        let mapping = crate::watch::mapping_generation();
        let valid =
            mapping == self.mapping
                && self.tokens.len() == runs.len()
                && self.tokens.iter().zip(runs).all(|(token, &list)| {
                    *token == ResourceGenerationToken::capture(list, mapping)
                });
        tracing::debug!(target:"scarlett_gpu::submission_packet", stage, valid,
            lists=self.tokens.len(), edges=self.graph.edges.len(), explicit_edges=self.graph.explicit_edges, opaque_nodes=self.opaque_nodes,
            "submission_packet_audit");
        // Even a valid token does not establish content stability. No speculative
        // results are consumed by the legacy submit path.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn node(start: usize, len: usize, kind: AccessKind) -> Node {
        let mut n = Node::default();
        n.add(start, len, kind);
        n
    }
    #[test]
    fn submission_packet_raw_war_waw_and_disjoint() {
        use AccessKind::*;
        let nodes = [
            node(10, 10, Read),
            node(15, 10, Read),
            node(16, 3, Write),
            node(19, 1, Write),
            node(16, 1, Write),
        ];
        let graph = SubmissionDependencyGraph::build(&nodes);
        assert_eq!(
            graph.edges,
            vec![(0, 2), (1, 2), (0, 3), (1, 3), (0, 4), (1, 4), (2, 4)]
        );
    }
    #[test]
    fn submission_packet_unknown_and_overflow_are_barriers() {
        use AccessKind::*;
        let a = node(10, 10, Read);
        let b = node(usize::MAX, 2, Read);
        let c = node(20, 1, Write);
        assert!(b.opaque);
        assert_eq!(
            SubmissionDependencyGraph::build(&[a, b, c]).edges,
            vec![(0, 1), (1, 2)]
        );
    }
    #[test]
    fn submission_packet_epoch_and_mapping_are_distinct() {
        let token = ResourceGenerationToken {
            list_identity: 1,
            list_epoch: 2,
            mapping: (3, 4),
        };
        assert_ne!(
            token,
            ResourceGenerationToken {
                list_epoch: 3,
                ..token
            }
        );
        assert_ne!(
            token,
            ResourceGenerationToken {
                list_identity: 2,
                ..token
            }
        );
        assert_ne!(
            token,
            ResourceGenerationToken {
                mapping: (3, 5),
                ..token
            }
        );
    }
}
