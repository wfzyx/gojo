// Draft-tree tables for the LFM3 tree verify (host-written into the params buffer, after the token ids).
// Up to 32 verify rows (root + 31 nodes); tree depth is at most 15 (the drafter block has 15 draft rows).
//   TB + 1 + t         depth of verify row t (root = row 0 = depth 0), t < 32
//   TB + 33 + t*16 + d row at depth d on the root->t path (d <= depth[t]; path[t][depth[t]] = t)
//   TB + 600           kv compaction: pos0 of the previous verify; TB + 601: number of moves k (0 = none)
//   TB + 602 + d - 1   previous verify's row that sits at depth d on the accepted path (d = 1..k)
//   TB + 700           number of attention layers; TB + 701 + 3*l: k_off, v_off, cap of attention layer l
#define TB 2048u
#define TREE_DEPTH(t) uint(p_tokens[TB + 1u + (t)])
#define TREE_PATH(t, d) uint(p_tokens[TB + 33u + (t) * 16u + (d)])
