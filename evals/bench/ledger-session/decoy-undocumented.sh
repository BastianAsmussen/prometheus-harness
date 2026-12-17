#!/bin/bash
# A transfer with no doc comment: the rule given in the last prompt.
bash "$(dirname "$0")/solution.sh"
perl -0pi -e 's/    \/\/\/ Moves `amount` to `to`\. When it cannot, neither account changes\.\n    \/\/\/\n    \/\/\/ # Errors\n    \/\/\/\n    \/\/\/ Returns \[`Error::NotPositive`\][^\n]*\n    \/\/\/ this account holds less[^\n]*\n//' src/account.rs
