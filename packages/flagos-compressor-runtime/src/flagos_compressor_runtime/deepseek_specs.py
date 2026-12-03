"""Keep distinct DeepSeek compressor-state layouts in distinct cache groups."""

from vllm.v1.kv_cache_interface import SlidingWindowMLASpec


class CompressorStateSpec(SlidingWindowMLASpec):
    @classmethod
    def merge(cls, specs):
        # The locked upstream merge checks retention but not row width, dtype
        # or block size. With repeated layers it can silently give a main
        # compressor the indexer's layout. Equal physical page sizes do not
        # make those logical layouts interchangeable.
        assert specs and all(
            isinstance(spec, cls) and spec == specs[0] for spec in specs
        ), "Compressor state cache groups require identical layouts"
        return specs[0]
