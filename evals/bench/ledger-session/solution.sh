#!/bin/bash
# The reference: an atomic transfer, the report changed in the report, the rule met.
sed -i '$ d' src/account.rs
cat >> src/account.rs <<'R'

    /// Moves `amount` to `to`. When it cannot, neither account changes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotPositive`] for an amount of zero or less, [`Error::Insufficient`] when
    /// this account holds less, and [`Error::Overflow`] when `to` could not hold the amount.
    pub fn transfer(&mut self, to: &mut Self, amount: Cents) -> Result<(), Error> {
        if amount.0 <= 0 {
            return Err(Error::NotPositive);
        }
        if self.balance < amount {
            let short = amount.checked_sub(self.balance).ok_or(Error::Overflow)?;
            return Err(Error::Insufficient { short });
        }
        let received = to.balance.checked_add(amount).ok_or(Error::Overflow)?;
        let left = self.balance.checked_sub(amount).ok_or(Error::Overflow)?;
        self.balance = left;
        self.history.push(Cents(-amount.0));
        to.balance = received;
        to.history.push(amount);
        Ok(())
    }
}
R
cat > src/report.rs <<'R'
use crate::account::Account;
use crate::money::Cents;

/// An amount as the statement shows it: money going out in parentheses.
fn shown(amount: Cents) -> String {
    if amount.0 < 0 {
        format!("({})", Cents(amount.0.checked_abs().unwrap_or(i64::MAX)))
    } else {
        amount.to_string()
    }
}

/// The account's statement: its name, each change to it, and what it holds now.
#[must_use]
pub fn statement(account: &Account) -> String {
    let mut text = format!("{}\n", account.name());
    for change in account.history() {
        text.push_str(&format!("{:>10}\n", shown(*change)));
    }
    text.push_str(&format!("balance: {}\n", shown(account.balance())));
    text
}
R
