"""The task runner (``tasks.runner``): settings it applies around every task."""


def test_the_compilation_cache_is_on_under_slurm_or_where_asked(tmp_path, monkeypatch):
    """JAX's persistent cache: the folder named by GAIA_SEISMO_JAX_CACHE, "off" for none, the home directory's under
    Slurm, none elsewhere."""
    import jax

    from gaia_asteroseismology.tasks.runner import compilation_cache
    before = jax.config.jax_compilation_cache_dir
    try:
        assert compilation_cache({}) is None
        assert compilation_cache({"GAIA_SEISMO_JAX_CACHE": "off", "SLURM_JOB_ID": "1"}) is None
        assert compilation_cache({"GAIA_SEISMO_JAX_CACHE": str(tmp_path / "c")}) == tmp_path / "c"
        assert (tmp_path / "c").is_dir() and jax.config.jax_compilation_cache_dir == str(tmp_path / "c")
        monkeypatch.setenv("HOME", str(tmp_path))
        assert compilation_cache({"SLURM_JOB_ID": "1"}) == tmp_path / ".cache" / "gaia-seismo" / "jax"
    finally:
        jax.config.update("jax_compilation_cache_dir", before)
