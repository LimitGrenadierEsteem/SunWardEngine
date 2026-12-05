use super::DueTextures;

#[test]
fn partition_matches_full_sort() {
    let mut seed = 17u64;
    for size in [0, 1, 2, 3, 15, 100, 4096, 33000] {
        for max in [0, 1, 2, 3, 7, 63, 4096, 65536] {
            for ratio in [0, 1, 3, 7, 8] {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                for i in 0..size {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let dest = if (seed >> 32) % 8 < ratio {
                        &mut a
                    } else {
                        &mut b
                    };
                    dest.push((i, u64::from(i) + 1));
                }
                for items in [&mut a, &mut b] {
                    for j in (1..items.len()).rev() {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        items.swap(j, (seed >> 32) as usize % (j + 1));
                    }
                }
                let full = DueTextures {
                    again: a.clone(),
                    fresh: b.clone(),
                }
                .ordered(max, false);
                let partitioned = DueTextures { again: a, fresh: b }.ordered(max, true);
                assert_eq!(full, partitioned);
            }
        }
    }
}
