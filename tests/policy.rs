use credit_policy::{approve, bounded_pd, default_12m, risk_band, tree_child};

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
