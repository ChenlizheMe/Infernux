import infernux.shader as shader


class TemporalAAQuad(shader.fullscreen):
    """Private program variant of the built-in TAA shader."""

    shader_id = "infernux/internal/temporal_aa_quad"
    hidden = True
