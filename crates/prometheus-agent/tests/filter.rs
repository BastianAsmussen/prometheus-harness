//! `--allowed-tools` and `--disallowed-tools`: which tool names the model is offered.

use prometheus_agent::ToolFilter;

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

#[test]
fn an_empty_filter_permits_everything() {
    let filter = ToolFilter::default();
    assert!(filter.is_empty());
    assert!(filter.permits("bash"));
}

#[test]
fn an_allow_list_keeps_only_what_it_names_and_a_deny_list_wins() {
    let filter = ToolFilter {
        allow: names(&["read", "grep", "bash"]),
        deny: names(&["bash"]),
    };
    assert!(filter.permits("read"));
    assert!(filter.permits("grep"));
    assert!(!filter.permits("bash"), "denied beats allowed");
    assert!(!filter.permits("edit"), "not on the allow list");
    let only_deny = ToolFilter {
        allow: Vec::new(),
        deny: names(&["web_fetch"]),
    };
    assert!(only_deny.permits("bash"));
    assert!(!only_deny.permits("web_fetch"));
}
