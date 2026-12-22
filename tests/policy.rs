use credit_policy::{approve, bounded_pd, default_12m, risk_band, tree_child, walk_tree, probability, ordered_float_bits, monotone_pair, rule_conflict, pd_basis_points, all_checks};

#[test]
fn pd_limits_and_approval() {
    for raw in [0, 1, 9999, 10000, 10001, u32::MAX] {
        assert_eq!(bounded_pd(raw), raw.min(10000));
    }
    assert!(approve(1500, 1500));
    assert!(!approve(1501, 1500));
    assert!(!approve(0, 10001));
    assert!(!approve(10001, 10001));
}

#[test]
fn bands_and_target_boundaries() {
    for (pd, expected) in [(0, 0), (500, 0), (501, 1), (1500, 1), (1501, 2), (10000, 2)] {
        assert_eq!(risk_band(pd), expected);
    }
    assert!(default_12m(true, 8));
    assert!(!default_12m(true, 9));
    assert!(!default_12m(false, 0));
    assert!(!default_12m(true, u32::MAX));
}

#[test]
fn tree_edges_advance_and_reject_invalid() {
    assert_eq!(tree_child(0, 1, 2, 3, true), 1);
    assert_eq!(tree_child(0, 1, 2, 3, false), 2);
    assert_eq!(tree_child(1, 1, 0, 3, true), 3);
    assert_eq!(tree_child(1, 1, 0, 3, false), 3);
    assert_eq!(tree_child(0, 3, u32::MAX, 3, true), 3);
    assert_eq!(tree_child(0, 3, u32::MAX, 3, false), 3);
}

#[test]
fn total_traversal_and_probability() {
    assert_eq!(walk_tree(&[1, 1, 2], &[2, 1, 2], &[0, 0, 0], &[true]), 1);
    assert_eq!(walk_tree(&[1, 1, 2], &[2, 1, 2], &[0, 0, 0], &[false]), 2);
    assert_eq!(walk_tree(&[0, 1, 2], &[2, 1, 2], &[0, 0, 0], &[true]), 3);
    assert_eq!(walk_tree(&[1], &[], &[0], &[true]), 1);
    assert_eq!(walk_tree(&[], &[], &[], &[]), 0);
    for logit in [-1000.0, -30.0, -1.0, -0.0, 0.0, 1.0, 30.0, 1000.0] {
        let pd = probability(logit).unwrap();
        assert!((0.0..=1.0).contains(&pd));
        assert!((pd - 1.0 / (1.0 + (-logit).exp())).abs() <= 1e-15);
    }
    assert!(probability(f64::NAN).is_none());
    assert_eq!(probability(0.0), Some(0.5));
    assert_eq!(pd_basis_points(0.0), 0);
    assert_eq!(pd_basis_points(0.5), 5000);
    assert_eq!(pd_basis_points(1.0), 10000);
    assert_eq!(pd_basis_points(0.15005), (0.15005_f64 * 10000.0).round() as u32);
}

#[test]
fn monotone_pair_contract_boundaries() {
    let a = ordered_float_bits((-1.0_f64).to_bits());
    let b = ordered_float_bits(1.0_f64.to_bits());
    assert!(a < b);
    assert!(monotone_pair(0, 10, 10, 20, a, b, false, true));
    assert!(!monotone_pair(0, 10, 10, 20, b, a, false, true));
    assert!(monotone_pair(0, 10, 10, 20, b, a, true, true));
    assert!(monotone_pair(20, 30, 0, 10, b, a, false, true));
    assert!(rule_conflict(1, 2));
    assert!(!rule_conflict(0, 2));
    assert!(all_checks(&[]));
    assert!(all_checks(&[true, true]));
    assert!(!all_checks(&[true, false, true]));
}
