# Full disk

When the volume is at 100% and the writer logs ERR-2210, stop that writer before you delete files. Deleting under a live writer just fills the hole again.

# Inodes

Free bytes do not mean the disk can create a file. INODE-FULL in the kernel log means you are out of inodes. Clear small temp files, not one big archive.
