from typing import Any

import psycopg2

from configs.database import DB_CONFIG


PORTFOLIO_VALUE_USD = 100_000.0
MAX_TOTAL_EXPOSURE_PCT = 30.0
MAX_ASSET_ALLOCATION_PCT = 10.0

BASE_SCORE = 50.0

STRATEGY_SCORES = {
    "MOMENTUM": 25.0,
    "MEAN_REVERSION": 20.0,
}

ML_VOTE_SCORES = {
    "SUPPORT": 25.0,
    "NEUTRAL": 10.0,
    "AGAINST": -20.0,
}

POSITIVE_RETURN_BONUS = 10.0


def calculate_raw_score(
    strategy: str,
    ml_vote: str,
    predicted_return: float,
) -> float:
    score = BASE_SCORE
    score += STRATEGY_SCORES.get(strategy, 0.0)
    score += ML_VOTE_SCORES.get(ml_vote, 0.0)

    if predicted_return > 0:
        score += POSITIVE_RETURN_BONUS

    return max(score, 0.0)


def build_allocations(
    candidates: list[dict[str, Any]],
    available_exposure_pct: float,
) -> tuple[list[dict[str, Any]], float]:

    if available_exposure_pct <= 0 or not candidates:
        return [], max(100.0 - MAX_TOTAL_EXPOSURE_PCT, 0.0)

    total_score = sum(
        candidate["raw_score"]
        for candidate in candidates
    )

    allocated_candidates: list[dict[str, Any]] = []

    for candidate in candidates:

        if total_score > 0:
            allocation_pct = (
                candidate["raw_score"] / total_score
            ) * available_exposure_pct
        else:
            allocation_pct = 0.0

        allocation_pct = min(
            allocation_pct,
            MAX_ASSET_ALLOCATION_PCT,
        )

        position_size_usd = (
            PORTFOLIO_VALUE_USD
            * allocation_pct
            / 100.0
        )

        allocated_candidates.append(
            {
                **candidate,
                "allocation_pct": allocation_pct,
                "position_size_usd": position_size_usd,
            }
        )

    newly_allocated_pct = sum(
        candidate["allocation_pct"]
        for candidate in allocated_candidates
    )

    return allocated_candidates, newly_allocated_pct


def main() -> None:

    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cursor:

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS portfolio_construction_results (
                    id BIGSERIAL PRIMARY KEY,
                    symbol TEXT,
                    selected_strategy TEXT,
                    final_decision TEXT,
                    ml_vote TEXT,
                    predicted_return_5m DOUBLE PRECISION,
                    raw_score DOUBLE PRECISION,
                    allocation_pct DOUBLE PRECISION,
                    position_size_usd DOUBLE PRECISION,
                    cash_remaining_pct DOUBLE PRECISION,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
                """
            )

            cursor.execute(
                "TRUNCATE TABLE portfolio_construction_results;"
            )

            # ----------------------------------------------------------
            # EXISTING PORTFOLIO STATE
            # ----------------------------------------------------------

            cursor.execute(
                """
                SELECT
                    COALESCE(SUM(position_size_usd), 0)
                FROM paper_positions
                WHERE position_status = 'OPEN';
                """
            )

            open_exposure_usd = float(cursor.fetchone()[0] or 0.0)

            open_exposure_pct = (
                open_exposure_usd
                / PORTFOLIO_VALUE_USD
                * 100.0
            )

            available_exposure_pct = max(
                MAX_TOTAL_EXPOSURE_PCT - open_exposure_pct,
                0.0,
            )

            # Symbols already owned must not consume new allocation.
            cursor.execute(
                """
                SELECT symbol
                FROM paper_positions
                WHERE position_status = 'OPEN';
                """
            )

            open_symbols = {
                row[0]
                for row in cursor.fetchall()
            }

            # ----------------------------------------------------------
            # NEW BUY CANDIDATES
            # ----------------------------------------------------------

            cursor.execute(
                """
                SELECT
                    symbol,
                    selected_strategy,
                    final_decision,
                    ml_vote,
                    predicted_return_5m
                FROM final_strategy_decisions
                WHERE final_decision = 'BUY';
                """
            )

            buy_rows = cursor.fetchall()

            candidates: list[dict[str, Any]] = []

            for (
                symbol,
                strategy,
                decision,
                ml_vote,
                predicted_return,
            ) in buy_rows:

                if symbol in open_symbols:
                    continue

                pred_return = (
                    float(predicted_return)
                    if predicted_return is not None
                    else 0.0
                )

                candidates.append(
                    {
                        "symbol": symbol,
                        "strategy": strategy,
                        "decision": decision,
                        "ml_vote": ml_vote,
                        "pred_return": pred_return,
                        "raw_score": calculate_raw_score(
                            strategy=strategy,
                            ml_vote=ml_vote,
                            predicted_return=pred_return,
                        ),
                    }
                )

            allocated_candidates, newly_allocated_pct = (
                build_allocations(
                    candidates=candidates,
                    available_exposure_pct=available_exposure_pct,
                )
            )

            projected_exposure_pct = min(
                open_exposure_pct + newly_allocated_pct,
                100.0,
            )

            cash_remaining_pct = max(
                100.0 - projected_exposure_pct,
                0.0,
            )

            for item in allocated_candidates:

                cursor.execute(
                    """
                    INSERT INTO portfolio_construction_results (
                        symbol,
                        selected_strategy,
                        final_decision,
                        ml_vote,
                        predicted_return_5m,
                        raw_score,
                        allocation_pct,
                        position_size_usd,
                        cash_remaining_pct
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        item["symbol"],
                        item["strategy"],
                        item["decision"],
                        item["ml_vote"],
                        item["pred_return"],
                        item["raw_score"],
                        item["allocation_pct"],
                        item["position_size_usd"],
                        cash_remaining_pct,
                    ),
                )

            print("==============================")
            print("PORTFOLIO CONSTRUCTION ENGINE")
            print("==============================")

            print(
                "Portfolio value:",
                f"${PORTFOLIO_VALUE_USD:,.2f}",
            )

            print(
                "Existing open exposure:",
                f"${open_exposure_usd:,.2f}",
                f"({open_exposure_pct:.2f}%)",
            )

            print(
                "Maximum total exposure:",
                f"{MAX_TOTAL_EXPOSURE_PCT:.2f}%",
            )

            print(
                "Exposure available for new trades:",
                f"{available_exposure_pct:.2f}%",
            )

            print(
                "New exposure proposed:",
                f"{newly_allocated_pct:.2f}%",
            )

            print(
                "Projected total exposure:",
                f"{projected_exposure_pct:.2f}%",
            )

            print(
                "Cash remaining:",
                f"{cash_remaining_pct:.2f}%",
            )

            print(
                "New BUY candidates:",
                len(allocated_candidates),
            )

            cursor.execute(
                """
                SELECT
                    symbol,
                    selected_strategy,
                    final_decision,
                    ml_vote,
                    ROUND(raw_score::numeric, 2),
                    ROUND(allocation_pct::numeric, 2),
                    ROUND(position_size_usd::numeric, 2),
                    ROUND(cash_remaining_pct::numeric, 2)
                FROM portfolio_construction_results
                ORDER BY allocation_pct DESC;
                """
            )

            rows = cursor.fetchall()

            if not rows:
                print(
                    "No new BUY allocation available this cycle."
                )

            for row in rows:
                print(
                    f"{row[0]} | "
                    f"strategy={row[1]} | "
                    f"decision={row[2]} | "
                    f"ml={row[3]} | "
                    f"score={row[4]} | "
                    f"allocation={row[5]}% | "
                    f"position=${row[6]} | "
                    f"cash_remaining={row[7]}%"
                )


if __name__ == "__main__":
    main()
