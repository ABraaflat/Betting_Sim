"""
🤖 App vs Me — your bets compared with the four app bots, with charts.
Used by bet_board.py:  compare_tab.render(day)
"""
import json

import altair as alt
import pandas as pd
import streamlit as st

import tracker

YOU = "🙋 You"
ORDER = [YOU] + tracker.BOTS
# colorblind-checked on the app's dark background (validated as a 5-color set, in this order)
COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]
TEXT, MUTED, GRID = "#e6e9ef", "#9aa3b5", "#2a3142"
DONE = ["won", "lost", "push"]


def _style(chart, height=300):
    return (chart.properties(height=height, background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID, tickColor=GRID,
                            labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=TEXT, titleColor=MUTED, orient="top", labelFontSize=12, symbolStrokeWidth=3)
            .configure_title(color=TEXT, fontSize=14, anchor="start"))


def _color(field="bettor", legend=True):
    return alt.Color(f"{field}:N", scale=alt.Scale(domain=ORDER, range=COLORS),
                     legend=alt.Legend(title=None) if legend else None, sort=ORDER)


def _market(legs, kind):
    if kind != "Single":
        return "Parlay"
    try:
        return json.loads(legs)[0]["market"]
    except Exception:
        return "?"


def _key(legs, kind):
    if kind != "Single":
        return None
    try:
        L = json.loads(legs)[0]
        return (L["league"], str(L["game_id"]), L["market"], L["side"], float(L["point"]))
    except Exception:
        return None


def _prep():
    mine = tracker.load("mine").assign(bettor=YOU)
    bots = tracker.load("bots")
    bots = bots.assign(bettor=bots.source)
    df = pd.concat([mine, bots], ignore_index=True) if len(bots) else mine
    if df.empty:
        return df
    df["profit"] = pd.to_numeric(df.profit, errors="coerce")
    df["hit_p"] = pd.to_numeric(df.hit_p, errors="coerce")
    df["price"] = pd.to_numeric(df.price, errors="coerce")
    df["market"] = [_market(L, k) for L, k in zip(df.legs, df.kind)]
    df["key"] = [_key(L, k) for L, k in zip(df.legs, df.kind)]
    df["date"] = pd.to_datetime(df.date, errors="coerce")
    df["league"] = df.league.where(~df.league.astype(str).str.contains("/"), "Mixed parlay")
    return df


def _scoreboard(g, all_df):
    rows = []
    for b in ORDER:
        d = g[g.bettor == b]
        w, l, p = (d.status == "won").sum(), (d.status == "lost").sum(), (d.status == "push").sum()
        n = len(d)
        rows.append({"Bettor": b, "Bets": n, "Record": f"{w}-{l}" + (f"-{p}" if p else ""),
                     "Profit": round(d.profit.sum(), 2) if n else 0.0,
                     "ROI %": round(d.profit.sum() / (n * 10) * 100, 1) if n else 0.0,
                     "Win %": round(w / (w + l) * 100, 1) if w + l else None,
                     "Expected win %": round(d.hit_p.mean() * 100, 1) if n else None,
                     "Open": int(((all_df.bettor == b) & (all_df.status == "open")).sum())})
    return pd.DataFrame(rows)


def render(day):
    df = _prep()
    st.caption("Four app bots bet $10 on their own every morning — each one follows a different tab. "
               "Compare them with the bets you actually picked. Short runs are mostly luck: give it a few weeks.")

    # ---------------------------------------------------------------- filters (one row)
    c1, c2 = st.columns([1, 2])
    span = c1.selectbox("Time range", ["Last 7 days", "Last 30 days", "All time"], index=2, key="cmp_span")
    who = c2.multiselect("Show", ORDER, default=ORDER, key="cmp_who")
    if df.empty:
        st.info("No bets yet. The bots place their first bets on the next morning robot run "
                "(or when you open the board with games on it).")
        return
    if span != "All time":
        cutoff = pd.Timestamp(day) - pd.Timedelta(days=7 if span == "Last 7 days" else 30)
        df = df[df.date > cutoff]
    df = df[df.bettor.isin(who)]
    g = df[df.status.isin(DONE)].copy()

    # ---------------------------------------------------------------- scoreboard
    sb = _scoreboard(g, df)
    sb = sb[sb.Bettor.isin(who)]
    best = sb[sb.Bets > 0].sort_values("Profit", ascending=False).head(1)
    if len(best):
        b = best.iloc[0]
        st.markdown(f"**Leader:** {b.Bettor} at **{'+' if b.Profit >= 0 else '−'}${abs(b.Profit):.2f}** "
                    f"over {int(b.Bets)} graded bets")
    st.dataframe(sb, hide_index=True, width="stretch",
                 column_config={"Profit": st.column_config.NumberColumn(format="dollar"),
                                "ROI %": st.column_config.NumberColumn(format="%.1f%%"),
                                "Win %": st.column_config.NumberColumn(format="%.1f%%"),
                                "Expected win %": st.column_config.NumberColumn(format="%.1f%%")})

    if g.empty:
        st.info("Nothing graded yet in this time range — charts show up once games finish.")
    else:
        # ------------------------------------------------------------ 1. running profit
        daily_p = g.groupby(["bettor", "date"]).profit.sum().reset_index()
        dates = pd.date_range(daily_p.date.min(), daily_p.date.max(), freq="D")
        full = (daily_p.set_index(["bettor", "date"]).profit
                .reindex(pd.MultiIndex.from_product([[b for b in ORDER if b in set(daily_p.bettor)], dates],
                                                    names=["bettor", "date"]), fill_value=0).reset_index())
        full["cum"] = full.groupby("bettor").profit.cumsum().round(2)
        full["day_p"] = full.profit.round(2)
        full["is_end"] = (full.date == full.date.max()).astype(int)
        base = alt.Chart(full).encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d")),
                                      y=alt.Y("cum:Q", title="Running profit ($)"))
        lines = base.mark_line(strokeWidth=2).encode(color=_color())
        ends = base.transform_filter("datum.is_end == 1").mark_point(
            size=70, filled=True, stroke="#0e1117", strokeWidth=2).encode(color=_color(legend=False))
        tips = base.mark_point(size=400, opacity=0).encode(
            tooltip=[alt.Tooltip("bettor:N", title="Bettor"), alt.Tooltip("date:T", title="Date", format="%a %b %d"),
                     alt.Tooltip("cum:Q", title="Running profit", format="$,.2f"),
                     alt.Tooltip("day_p:Q", title="That day", format="$,.2f")])
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=MUTED, strokeDash=[4, 4], strokeWidth=1).encode(y="y:Q")
        st.markdown("##### 📈 Running profit")
        st.altair_chart(_style(alt.layer(zero, lines, ends, tips)), width="stretch")

        a, b = st.columns(2)
        # ------------------------------------------------------------ 2. total profit
        tot = sb[sb.Bets > 0][["Bettor", "Profit", "Bets"]].rename(columns={"Bettor": "bettor"})
        tot["label"] = [f"{'+' if v >= 0 else '−'}${abs(v):,.2f}" for v in tot.Profit]
        pad = max(10.0, tot.Profit.abs().max() * 0.25)
        bars = alt.Chart(tot).encode(
            y=alt.Y("bettor:N", sort=ORDER, title=None, axis=alt.Axis(labelLimit=180)),
            x=alt.X("Profit:Q", title="Total profit ($)",
                    scale=alt.Scale(domain=[min(0, tot.Profit.min()) - pad, max(0, tot.Profit.max()) + pad])))
        chart = (bars.mark_bar(cornerRadiusEnd=4, height=22).encode(
                    color=_color(legend=False),
                    tooltip=[alt.Tooltip("bettor:N", title="Bettor"), alt.Tooltip("Profit:Q", format="$,.2f"),
                             alt.Tooltip("Bets:Q")])
                 + bars.transform_filter(alt.datum.Profit >= 0).mark_text(align="left", dx=6, color=TEXT, fontSize=12)
                    .encode(text="label:N")
                 + bars.transform_filter(alt.datum.Profit < 0).mark_text(align="right", dx=-6, color=TEXT, fontSize=12)
                    .encode(text="label:N")
                 + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q"))
        a.markdown("##### 💵 Total profit")
        a.altair_chart(_style(chart, 230), width="stretch")

        # ------------------------------------------------------------ 3. win % vs expected
        wv = sb[sb.Bets > 0].rename(columns={"Bettor": "bettor"})
        wbars = alt.Chart(wv).encode(y=alt.Y("bettor:N", sort=ORDER, title=None, axis=alt.Axis(labelLimit=180)))
        chart = (wbars.mark_bar(cornerRadiusEnd=4, height=22).encode(
                    x=alt.X("Win %:Q", title="Actual win % (bar) vs expected (white tick)", scale=alt.Scale(domain=[0, 100])),
                    color=_color(legend=False),
                    tooltip=[alt.Tooltip("bettor:N", title="Bettor"), alt.Tooltip("Win %:Q", format=".1f"),
                             alt.Tooltip("Expected win %:Q", format=".1f"), alt.Tooltip("Record:N")])
                 + wbars.mark_tick(color=TEXT, thickness=3, size=30).encode(x="Expected win %:Q"))
        b.markdown("##### 🎯 Winning more than expected?")
        b.altair_chart(_style(chart, 230), width="stretch")

        # ------------------------------------------------------------ 4/5. by league and by bet type
        def grouped(field, title, data=None, order=None):
            data = g if data is None else data
            t = data.groupby(["bettor", field]).agg(Profit=("profit", "sum"), Bets=("profit", "size")).reset_index()
            t["Profit"] = t.Profit.round(2)
            return (alt.Chart(t).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X(f"{field}:N", title=None, axis=alt.Axis(labelAngle=0), sort=order),
                xOffset=alt.XOffset("bettor:N", sort=ORDER),
                y=alt.Y("Profit:Q", title="Profit ($)"), color=_color(),
                tooltip=[alt.Tooltip("bettor:N", title="Bettor"), alt.Tooltip(f"{field}:N", title=title),
                         alt.Tooltip("Profit:Q", format="$,.2f"), alt.Tooltip("Bets:Q")])
                + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=MUTED).encode(y="y:Q"))
        a, b = st.columns(2)
        a.markdown("##### 🏟️ Profit by league")
        a.altair_chart(_style(grouped("league", "League"), 280), width="stretch")
        b.markdown("##### 🧩 Profit by bet type")
        b.altair_chart(_style(grouped("market", "Bet type"), 280), width="stretch")

        # ------------------------------------------------------------ 6. favorites vs underdogs
        g2 = g[g.kind == "Single"].copy()
        if len(g2):
            g2["Bet style"] = pd.cut(g2.hit_p, [0, 0.45, 0.6, 1.0],
                                     labels=["Underdog (<45%)", "Coin flip (45–60%)", "Favorite (60%+)"]).astype(str)
            st.markdown("##### 🐶 Underdogs vs favorites")
            st.caption("Who makes money on longshots and who on safe picks. Based on each bet's chance to hit when it was placed.")
            st.altair_chart(_style(grouped("Bet style", "Bet style", g2,
                                    ["Underdog (<45%)", "Coin flip (45–60%)", "Favorite (60%+)"]), 280), width="stretch")

    # ---------------------------------------------------------------- overlap: your bets vs the bots'
    st.markdown("##### 🔀 Your picks vs the bots' picks")
    mine = df[df.bettor == YOU]
    botd = df[df.bettor != YOU]
    bot_keys = set(botd.key.dropna())
    if mine.empty:
        st.info("Log some bets to compare your choices with the bots'.")
    else:
        mg = mine[mine.status.isin(DONE)]
        both = mg[mg.key.isin(bot_keys)]
        only = mg[~mg.key.isin(bot_keys)]
        my_keys = set(mine.key.dropna())
        skipped = botd[botd.status.isin(DONE) & botd.key.notna() & ~botd.key.isin(my_keys)].drop_duplicates("key")

        def line(d):
            w, l = (d.status == "won").sum(), (d.status == "lost").sum()
            return dict(Bets=len(d), Record=f"{w}-{l}", Profit=round(d.profit.sum(), 2),
                        **{"Win %": round(w / (w + l) * 100, 1) if w + l else None})
        ov = pd.DataFrame([dict(Group="✅ Your bets the bots also made", **line(both)),
                           dict(Group="🙋 Your bets no bot made", **line(only)),
                           dict(Group="🚫 Bot bets you skipped", **line(skipped))])
        a, b = st.columns([3, 2])
        a.dataframe(ov, hide_index=True, width="stretch",
                    column_config={"Profit": st.column_config.NumberColumn(format="dollar"),
                                   "Win %": st.column_config.NumberColumn(format="%.1f%%")})
        sk = skipped.profit.sum()
        if len(skipped):
            b.markdown(f"Skipping those {len(skipped)} bot bets **{'saved' if sk < 0 else 'cost'} you "
                       f"${abs(sk):.2f}**." if sk else f"Skipping those {len(skipped)} bot bets broke even.")
        if len(only):
            b.markdown(f"Your own picks (no bot agreed): **{'+' if only.profit.sum() >= 0 else '−'}"
                       f"${abs(only.profit.sum()):.2f}** over {len(only)} bets.")

    # ---------------------------------------------------------------- today
    st.markdown(f"##### 📅 Bots' bets for {pd.Timestamp(day).strftime('%a %b %d')}")
    today = botd[botd.date == pd.Timestamp(day)] if len(botd) else botd
    if today.empty:
        st.caption("No bot bets for this date yet.")
    else:
        icon = {"won": "✅ Won", "lost": "❌ Lost", "push": "↩️ Push", "open": "⏳ Open"}
        for bname in tracker.BOTS:
            t = today[today.bettor == bname]
            if t.empty:
                continue
            with st.expander(f"{bname} — {len(t)} bet{'s' if len(t) > 1 else ''}", expanded=False):
                st.dataframe(pd.DataFrame({"League": t.league, "Bet": t.bet, "Game": t.game, "Odds": t.odds,
                                           "Book": t.book, "Hit %": t.hit_p * 100,
                                           "Result": t.status.map(icon), "Profit": t.profit}),
                             hide_index=True, width="stretch",
                             column_config={"Hit %": st.column_config.NumberColumn(format="%.0f%%"),
                                            "Profit": st.column_config.NumberColumn(format="$%.2f")})
