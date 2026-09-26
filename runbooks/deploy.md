# Before you ship

Run the migration against a copy. Tag the build RELEASE-44 and don't send an untagged commit to prod.

# During the window

Turn on SHIP-WINDOW and watch the error rate for fifteen minutes. If it climbs, stop. Don't "just finish the batch".

# After

Leave the flag up for HOLD-DAY. Write the tag you shipped into the release log before you sign off.
