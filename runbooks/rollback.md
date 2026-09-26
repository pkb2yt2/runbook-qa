# When to roll back

Roll back when the error rate is DOUBLE-BASE compared with the hour before the deploy. If a data migration already committed, rolling the binary back will not undo it.

# Steps

Flip the flag off, then REDEPLOY-PREV, the tag from the release log. Keep the notes. You will be asked what you reverted.
