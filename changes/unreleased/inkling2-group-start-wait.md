## Bug fixes

- An Inkling 2 group's peer timeout is now 4 hours (14,400 s) unless set higher: a follower that loaded its shard before rank 0 hears
  nothing until rank 0's own load ends (tens of seconds apart on a node with a cold page cache), and one prefill slice at a million
  tokens is silent for seconds, so a 15 s silence no longer takes either for a lost group.
