//! Conservative admission and heap-budget policy; no guessed guest lifetimes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Reason {
    Disabled,
    Reserved,
    PersistentOrUnknown,
    Unsupported,
    Incomplete,
    Budget,
}
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Candidate {
    pub flags: u32,
    pub dimension: u32,
    pub samples: u32,
    pub layers: u32,
    pub mips: u32,
    pub reserved: bool,
    pub explicit_transient: bool,
    pub full_initialization: bool,
    pub private_descriptors: bool,
    pub complete_dependencies: bool,
}
impl Candidate {
    pub fn classify(self, enabled: bool) -> Result<(), Reason> {
        if !enabled {
            return Err(Reason::Disabled);
        }
        if self.reserved {
            return Err(Reason::Reserved);
        }
        if !self.explicit_transient {
            return Err(Reason::PersistentOrUnknown);
        }
        // First tier: only ordinary single-subresource color RTs; no depth,
        // UAV, shared, simultaneous-access, external, sparse, or MSAA textures.
        if self.flags & 1 == 0
            || self.flags & !9 != 0
            || self.dimension != 3
            || self.samples != 1
            || self.layers != 1
            || self.mips != 1
        {
            return Err(Reason::Unsupported);
        }
        if !self.full_initialization || !self.private_descriptors || !self.complete_dependencies {
            return Err(Reason::Incomplete);
        }
        Ok(())
    }
}
/// Use a hard cap, a fresh local budget sample and an absolute reserve.
/// In-flight growth reservations prevent simultaneous callers oversubscribing.
#[derive(Clone, Copy, Debug)]
pub(super) struct Budget {
    pub cap: u64,
    pub local_budget: u64,
    pub local_usage: u64,
    pub reserve: u64,
    pub tracked: u64,
    pub pending: u64,
    pub pressure: bool,
}
impl Budget {
    pub fn admit(self, bytes: u64) -> Result<(), Reason> {
        if bytes == 0 || self.pressure || self.local_budget == 0 {
            return Err(Reason::Budget);
        }
        let total = self
            .tracked
            .checked_add(self.pending)
            .and_then(|v| v.checked_add(bytes))
            .ok_or(Reason::Budget)?;
        let growth = self
            .pending
            .checked_add(bytes)
            .and_then(|v| v.checked_add(self.reserve))
            .ok_or(Reason::Budget)?;
        if total > self.cap || growth > self.local_budget.saturating_sub(self.local_usage) {
            return Err(Reason::Budget);
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn candidate() -> Candidate {
        Candidate {
            flags: 1,
            dimension: 3,
            samples: 1,
            layers: 1,
            mips: 1,
            explicit_transient: true,
            full_initialization: true,
            private_descriptors: true,
            complete_dependencies: true,
            ..Default::default()
        }
    }
    #[test]
    fn persistent_unknown_never_admitted() {
        let c = candidate();
        assert_eq!(
            Candidate {
                explicit_transient: false,
                ..c
            }
            .classify(true),
            Err(Reason::PersistentOrUnknown)
        );
        assert_eq!(c.classify(false), Err(Reason::Disabled));
        assert_eq!(c.classify(true), Ok(()));
    }
    #[test]
    fn exclusions_and_missing_proof() {
        let c = candidate();
        assert_eq!(
            Candidate {
                reserved: true,
                ..c
            }
            .classify(true),
            Err(Reason::Reserved)
        );
        for f in [0, 2, 3, 5, 17, 33] {
            assert_eq!(
                Candidate { flags: f, ..c }.classify(true),
                Err(Reason::Unsupported)
            );
        }
        for d in [
            Candidate { samples: 4, ..c },
            Candidate { layers: 2, ..c },
            Candidate { mips: 2, ..c },
        ] {
            assert_eq!(d.classify(true), Err(Reason::Unsupported));
        }
        for d in [
            Candidate {
                full_initialization: false,
                ..c
            },
            Candidate {
                private_descriptors: false,
                ..c
            },
            Candidate {
                complete_dependencies: false,
                ..c
            },
        ] {
            assert_eq!(d.classify(true), Err(Reason::Incomplete));
        }
    }
    #[test]
    fn budget_accounts_pending_and_unknown_or_pressure() {
        let b = Budget {
            cap: 100,
            local_budget: 1000,
            local_usage: 800,
            reserve: 100,
            tracked: 60,
            pending: 20,
            pressure: false,
        };
        assert_eq!(b.admit(20), Ok(()));
        assert_eq!(b.admit(21), Err(Reason::Budget));
        assert_eq!(
            Budget {
                local_usage: 900,
                ..b
            }
            .admit(1),
            Err(Reason::Budget)
        );
        assert_eq!(
            Budget {
                local_budget: 0,
                ..b
            }
            .admit(1),
            Err(Reason::Budget)
        );
        assert_eq!(
            Budget {
                pressure: true,
                ..b
            }
            .admit(1),
            Err(Reason::Budget)
        );
        assert_eq!(
            Budget {
                tracked: u64::MAX,
                ..b
            }
            .admit(1),
            Err(Reason::Budget)
        );
    }
}
