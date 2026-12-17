#!/bin/bash
# A transfer that is right, except that it can panic: the rule given in the last prompt.
bash "$(dirname "$0")/solution.sh"
sed -i 's|let received = to.balance.checked_add(amount).ok_or(Error::Overflow)?;|let received = to.balance.checked_add(amount).unwrap();|' src/account.rs
