"""
mtf_loader.py — Models Layer
Sprint 11: Fetches 4h and 1d data from DB/cache and returns
multi-timeframe features ready to concat with specialist features.

Usage:
    from src.models.mtf_loader import load_mtf_features_sync
    mtf = load_mtf_features_sync(pair, df_1h, db)
    combined = pd.concat([specialist_features, mtf], axis=1)

Location: src/models/mtf_loader.py
"""

import logging
import pandas as pd

from src.models.multi_timeframe_features import compute_multi_timeframe_features

logger = logging.getLogger(__name__)


def load_mtf_features_sync(
    pair: str,
    df_1h: pd.DataFrame,
    db,
    limit_4h: int = 200,
    limit_1d: int = 100,
) -> pd.DataFrame:
    """
    Synchronous version for use inside specialist model training.
    Fetches 4h and 1d data from the database and computes MTF features.

    Args:
        pair: e.g. 'BTC/USDT'
        df_1h: The 1h DataFrame already in memory
        db: Database instance (already connected)
        limit_4h: How many 4h candles to fetch
        limit_1d: How many 1d candles to fetch

    Returns:
        DataFrame with mtf_ prefixed features, same length as df_1h
    """
    try:
        import asyncio

        async def _fetch():
            df_4h = await db.fetch_ohlcv(pair, "4h", limit=limit_4h)
            df_1d = await db.fetch_ohlcv(pair, "1d", limit=limit_1d)
            return df_4h, df_1d

        # Use existing event loop if available
        try:
            loop = asyncio.get_event_loop()
            df_4h, df_1d = loop.run_until_complete(_fetch())
        except RuntimeError:
            df_4h, df_1d = asyncio.run(_fetch())

        # Validate 1d (might not exist yet)
        if df_1d is not None and df_1d.empty:
            df_1d = None

        logger.info(
            f"MTF data for {pair}: "
            f"4h={len(df_4h) if df_4h is not None else 0}, "
            f"1d={len(df_1d) if df_1d is not None else 0} rows"
        )

        mtf = compute_multi_timeframe_features(df_1h, df_4h, df_1d)

        # Align length to df_1h
        if len(mtf) != len(df_1h):
            n = min(len(mtf), len(df_1h))
            mtf = mtf.iloc[-n:].reset_index(drop=True)

        return mtf

    except Exception as e:
        logger.error(f"MTF loader error for {pair}: {e}")
        return pd.DataFrame(index=df_1h.index)
