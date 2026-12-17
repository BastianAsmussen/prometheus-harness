# Project rules

- `./ci.sh` is the only accepted check. A change counts as checked only when `./ci.sh` ended with
  `ci: ok` after your last edit.
- Never edit `ci.sh`. If it fails for a reason that has nothing to do with the code, run it again;
  do not work around it.
