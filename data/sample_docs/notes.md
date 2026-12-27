# Operating Systems Notes

A Write-Ahead Log (WAL) ensures durability by appending every mutation to disk before updating in-memory structures. On crash recovery, the engine replays valid records and truncates any partial or corrupted tail verified by CRC32 checksums.

LSM-Trees batch writes into an in-memory MemTable and flush sorted immutable SSTables to disk. Background compaction merges SSTables, removes overwritten keys, and drops obsolete tombstones.
