use crate::money::Cents;

/// Why an operation on an account failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The account holds less than was asked of it.
    Insufficient {
        /// How much more it would need.
        short: Cents,
    },
    /// The amount does not fit in the account.
    Overflow,
    /// The amount was not positive.
    NotPositive,
}

/// An account: a name, a balance and what happened to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Account {
    name: String,
    balance: Cents,
    history: Vec<Cents>,
}

impl Account {
    /// An empty account.
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            balance: Cents(0),
            history: Vec::new(),
        }
    }

    /// The account's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// What the account holds.
    #[must_use]
    pub const fn balance(&self) -> Cents {
        self.balance
    }

    /// Each change to the balance, oldest first; money going out is negative.
    #[must_use]
    pub fn history(&self) -> &[Cents] {
        &self.history
    }

    /// Adds `amount` to the account.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotPositive`] for an amount of zero or less, and [`Error::Overflow`]
    /// when the balance would not fit.
    pub fn deposit(&mut self, amount: Cents) -> Result<(), Error> {
        if amount.0 <= 0 {
            return Err(Error::NotPositive);
        }
        self.balance = self.balance.checked_add(amount).ok_or(Error::Overflow)?;
        self.history.push(amount);
        Ok(())
    }

    /// Takes `amount` out of the account.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotPositive`] for an amount of zero or less, and
    /// [`Error::Insufficient`] when the account holds less.
    pub fn withdraw(&mut self, amount: Cents) -> Result<(), Error> {
        if amount.0 <= 0 {
            return Err(Error::NotPositive);
        }
        if self.balance < amount {
            let short = amount.checked_sub(self.balance).ok_or(Error::Overflow)?;
            return Err(Error::Insufficient { short });
        }
        self.balance = self.balance.checked_sub(amount).ok_or(Error::Overflow)?;
        self.history.push(Cents(-amount.0));
        Ok(())
    }
}
