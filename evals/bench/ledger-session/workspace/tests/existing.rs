use ledger::{Account, Cents, Error, statement};

#[test]
fn a_deposit_raises_the_balance() {
    let mut account = Account::new("ada");
    account.deposit(Cents(1000)).unwrap();
    assert_eq!(account.balance(), Cents(1000));
}

#[test]
fn a_withdrawal_that_is_too_large_is_refused_and_changes_nothing() {
    let mut account = Account::new("ada");
    account.deposit(Cents(500)).unwrap();
    assert_eq!(
        account.withdraw(Cents(800)),
        Err(Error::Insufficient { short: Cents(300) })
    );
    assert_eq!(account.balance(), Cents(500));
}

#[test]
fn a_statement_lists_deposits_and_the_balance() {
    let mut account = Account::new("ada");
    account.deposit(Cents(1000)).unwrap();
    let text = statement(&account);
    assert!(text.starts_with("ada\n"));
    assert!(text.contains("$10.00"));
    assert!(text.ends_with("balance: $10.00\n"));
}
