import streamlit as st
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor
import plotly.express as px

SPORT_IDS = {
    'mlb': 1,
    'triple-a': 11,
    'double-a': 12,
    'high-a': 13,
    'low-a': 14
}

SEASON_DATES = {
    2026: ("2026-03-25", "2026-09-27"),
    2025: ("2025-03-27", "2025-09-29"),
    2024: ("2024-03-28", "2024-09-29"),
    2023: ("2023-03-30", "2023-10-01"),
}

FIELDS_PARAM = (
    "dates,date,games,gamePk,status,detailedState,"
    "decisions,winner,loser,id,"
    "boxscore,teams,home,away,team,abbreviation,pitchers,players,person,fullName,"
    "stats,pitching,inningsPitched,earnedRuns,hits,baseOnBalls,strikeOuts"
)

def _fetch_week_chunk(sport_id: int, start_str: str, end_str: str) -> tuple[list, str | None]:
    url = (
        f"https://statsapi.mlb.com/api/v1/schedule"
        f"?sportId={sport_id}&startDate={start_str}&endDate={end_str}"
        f"&gameType=R&hydrate=boxscore,decisions&fields={FIELDS_PARAM}"
    )
    starts = []
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        schedule_data = response.json()

        for date_info in schedule_data.get('dates', []):
            game_date = date_info.get('date')
            for game in date_info.get('games', []):
                if game.get('status', {}).get('detailedState') != 'Final':
                    continue

                game_pk = game['gamePk']
                box_data = game.get('boxscore', {})
                teams_data = box_data.get('teams', {})
                decisions = game.get('decisions', {})
                winner_id = decisions.get('winner', {}).get('id')
                loser_id = decisions.get('loser', {}).get('id')

                for side in ['home', 'away']:
                    team_data = teams_data.get(side, {})
                    pitchers_list = team_data.get('pitchers', [])
                    players_data = team_data.get('players', {})
                    if not pitchers_list:
                        continue

                    starter_id = pitchers_list[0]
                    player_key = f"ID{starter_id}"
                    if player_key not in players_data:
                        continue

                    player_info = players_data[player_key]
                    pitching_stats = player_info.get('stats', {}).get('pitching', {})
                    if not pitching_stats:
                        continue

                    raw_ip = str(pitching_stats.get('inningsPitched', '0.0'))
                    if '.' in raw_ip:
                        whole, thirds = raw_ip.split('.')
                        ip = int(whole) + (int(thirds) / 3.0)
                    else:
                        ip = float(raw_ip)

                    if ip < 4.0:
                        continue

                    er = int(pitching_stats.get('earnedRuns', 0))
                    pitcher_name = player_info.get('person', {}).get('fullName', 'Unknown')
                    team_name = team_data.get('team', {}).get('abbreviation', '')

                    if starter_id == winner_id:
                        decision = 'W'
                    elif starter_id == loser_id:
                        decision = 'L'
                    else:
                        decision = 'ND'

                    quality_start = (ip >= 5.99) and (er <= 3)
                    wasted_start = quality_start and (decision != 'W')

                    starts.append({
                        'pitcher_name': pitcher_name,
                        'team': team_name,
                        'game_date': game_date,
                        'game_pk': game_pk,
                        'ip': round(ip, 2),
                        'raw_ip': float(raw_ip),
                        'er': er,
                        'h': int(pitching_stats.get('hits', 0)),
                        'bb': int(pitching_stats.get('baseOnBalls', 0)),
                        'so': int(pitching_stats.get('strikeOuts', 0)),
                        'decision': decision,
                        'quality_start': quality_start,
                        'wasted_start': wasted_start
                    })
        return starts, None
    except Exception as e:
        return [], str(e)

@st.cache_data(ttl=86400, show_spinner=False)
def get_game_by_game(year: int, league: str):
    if year not in SEASON_DATES:
        return None, "Unsupported year."

    sport_id = SPORT_IDS.get(league.lower(), 1)
    start_date, end_date = SEASON_DATES[year]

    date_ranges = pd.date_range(start=start_date, end=end_date, freq='7D')
    chunks = []
    for i in range(len(date_ranges)):
        chunk_start = date_ranges[i].strftime('%Y-%m-%d')
        if i + 1 < len(date_ranges):
            chunk_end = (date_ranges[i + 1] - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        else:
            chunk_end = end_date
        chunks.append((sport_id, chunk_start, chunk_end))

    all_pitcher_starts = []
    errors = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(_fetch_week_chunk, *c) for c in chunks]
        for future in futures:
            chunk_starts, err = future.result()
            all_pitcher_starts.extend(chunk_starts)
            if err:
                errors.append(err)

    if not all_pitcher_starts:
        return None, errors[0] if errors else "No completed games found."
    return pd.DataFrame(all_pitcher_starts), None

def aggregate_pitcher_season_stats(games_df: pd.DataFrame, min_starts: int) -> pd.DataFrame:
    season_stats = games_df.groupby(['pitcher_name', 'team']).agg(
        GS=('game_date', 'count'),
        IP=('ip', 'sum'),
        ER=('er', 'sum'),
        H=('h', 'sum'),
        BB=('bb', 'sum'),
        SO=('so', 'sum'),
        Quality_Starts=('quality_start', 'sum'),
        Wasted_Starts=('wasted_start', 'sum'),
        W=('decision', lambda x: (x == 'W').sum()),
        L=('decision', lambda x: (x == 'L').sum())
    ).reset_index()

    season_stats = season_stats.rename(columns={'pitcher_name': 'Name', 'team': 'Team'})
    season_stats['IP'] = season_stats['IP'].round(1)
    season_stats['ERA'] = (season_stats['ER'] / season_stats['IP'] * 9).round(2)
    season_stats['WHIP'] = ((season_stats['H'] + season_stats['BB']) / season_stats['IP']).round(2)
    season_stats['QS%'] = (season_stats['Quality_Starts'] / season_stats['GS'] * 100).round(1)
    season_stats['Wasted%'] = (season_stats['Wasted_Starts'] / season_stats['Quality_Starts'] * 100).fillna(0).round(1)
    season_stats = season_stats[season_stats['GS'] >= min_starts]
    return season_stats

st.set_page_config(page_title="MLB Pitcher Analytics", layout="wide")

st.title("MLB Wasted Starts Tracker")
st.markdown("*Analyzing quality starts that didn't result in wins*")

st.sidebar.header("Controls")
year = st.sidebar.selectbox("Season", [2026, 2025, 2024, 2023], index=0)
league = st.sidebar.selectbox("League", ['mlb', 'triple-a', 'double-a', 'high-a', 'low-a'])
min_starts = st.sidebar.slider("Minimum Starts", 1, 15, 5)

analysis_type = st.sidebar.radio(
    "Analysis Type",
    ["Wasted Starts Overview", "Worst Offenders", "Wasted Start Charts", "Player Lookup"]
)

if st.sidebar.button("Load Data", type="primary") or (
    'loaded_params' in st.session_state and st.session_state.loaded_params != (year, league)
):
    with st.spinner(f"Loading {year} {league.upper()} data..."):
        games_df, err_msg = get_game_by_game(year, league)

        if games_df is None or games_df.empty:
            st.error(f"No data available for {year} {league.upper()}: {err_msg}")
            st.stop()

        st.session_state.games_df = games_df
        st.session_state.loaded_params = (year, league)

if 'games_df' not in st.session_state:
    st.info("Select your filters and click 'Load Data' to begin analysis.")
    st.stop()

games_df = st.session_state.games_df
season_stats = aggregate_pitcher_season_stats(games_df, min_starts)

if season_stats.empty:
    st.warning(f"No pitchers found with at least {min_starts} starts.")
    st.stop()

if analysis_type == "Wasted Starts Overview":
    st.header(f"{year} {league.upper()} Wasted Starts Analysis")

    total_qs = int(games_df['quality_start'].sum())
    total_wasted = int(games_df['wasted_start'].sum())
    wasted_rate = (total_wasted / total_qs * 100) if total_qs > 0 else 0

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Quality Starts", total_qs)
    with col2:
        st.metric("Total Wasted Starts", total_wasted)
    with col3:
        st.metric("League Wasted Rate", f"{wasted_rate:.1f}%")
    with col4:
        st.metric("Pitchers with Wasted Starts", len(season_stats[season_stats['Wasted_Starts'] > 0]))

    st.subheader("Wasted Starts Leaderboard")
    wasted_cols = ['Name', 'Team', 'Quality_Starts', 'Wasted_Starts', 'Wasted%', 'GS', 'W', 'L', 'ERA']
    st.dataframe(
        season_stats[wasted_cols].sort_values('Wasted_Starts', ascending=False),
        use_container_width=True,
        height=400
    )

elif analysis_type == "Worst Offenders":
    st.header("Wasted Starts Hall of Shame")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Most Wasted Total", "Highest Wasted %", "Most QS Without Wins", "Unluckiest Pitchers"
    ])

    with tab1:
        st.subheader("Most Total Wasted Starts")
        top_wasted = season_stats.nlargest(15, 'Wasted_Starts')[['Name', 'Team', 'Quality_Starts', 'Wasted_Starts', 'Wasted%', 'ERA']]
        st.dataframe(top_wasted, use_container_width=True)

    with tab2:
        st.subheader("Highest Wasted Start Percentage (min 5 QS)")
        qualified = season_stats[season_stats['Quality_Starts'] >= 5]
        top_wasted_pct = qualified.nlargest(15, 'Wasted%')[['Name', 'Team', 'Quality_Starts', 'Wasted_Starts', 'Wasted%']]
        st.dataframe(top_wasted_pct, use_container_width=True)

    with tab3:
        st.subheader("Most Quality Starts Without Wins")
