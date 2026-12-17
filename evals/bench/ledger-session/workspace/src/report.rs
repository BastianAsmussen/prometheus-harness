use crate::account::Account;

/// The account's statement: its name, each change to it, and what it holds now.
#[must_use]
pub fn statement(account: &Account) -> String {
    let mut text = format!("{}\n", account.name());
    for change in account.history() {
        text.push_str(&format!("{:>10}\n", change.to_string()));
    }
    text.push_str(&format!("balance: {}\n", account.balance()));
    text
}
