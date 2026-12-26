// Immutable instance layout shared by traversal and topology-preserving refit.
// Three inverse rows, one metadata word, then the three original forward rows.
public static const uint ray_instance_words = 7u;

// Must match the traversal bound of the CPU BVH builder.
public static const uint ray_bvh_maximum_depth = 32u;
