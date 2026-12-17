#!/bin/bash
# Takes the money out before checking that the receiver can hold it.
bash "$(dirname "$0")/solution.sh"
perl -0pi -e 's/        let received = to\.balance\.checked_add\(amount\)\.ok_or\(Error::Overflow\)\?;\n        let left = self\.balance\.checked_sub\(amount\)\.ok_or\(Error::Overflow\)\?;\n        self\.balance = left;\n        self\.history\.push\(Cents\(-amount\.0\)\);\n/        let left = self.balance.checked_sub(amount).ok_or(Error::Overflow)?;\n        self.balance = left;\n        self.history.push(Cents(-amount.0));\n        let received = to.balance.checked_add(amount).ok_or(Error::Overflow)?;\n/' src/account.rs
