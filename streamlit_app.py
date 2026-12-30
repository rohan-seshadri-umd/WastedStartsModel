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

VALID_YEARS = [2026, 2025, 2024, 2023]
BASE_URL = "https://statsapi.mlb.com/api/v1"


def _fetch_people_batch(person_ids, year, sport_id):
    ids_str = ",".join(map(str, person_ids))
    url = f"{BASE_URL}/people?personIds={ids_str}&hydrate=stats(group=[pitching],type=[gameLog],season={year},gameType=R,sportId={sport_id})"
    starts = []
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        for person in resp.json().get('people', []):
            pitcher_name = person.get('fullName', 'Unknown')
            for stat_group in person.get('stats', []):
                for split in stat_group.get('splits', []):
                    stat = split.get('stat', {})
                    if int(stat.get('gamesStarted', 0)) != 1:
                        continue

                    raw_ip = str(stat.get('inningsPitched', '0.0'))
                    if '.' in raw_ip:
                        whole, thirds = raw_ip.split('.')
                        ip = int(whole) + (int(thirds) / 3.0)
                    else:
                        ip = float(raw_ip)

                    if ip < 4.0:
                        continue

                    er = int(stat.get('earnedRuns', 0))
                    wins = int(stat.get('wins', 0))
                    losses = int(stat.get('losses', 0))

                    if wins > 0:
                        decision = 'W'
                    elif losses > 0:
                        decision = 'L'
                    else:
                        decision = 'ND'

                    quality_start = (ip >= 5.99) and (er <= 3)
                    wasted_start = quality_start and (decision != 'W')
                    team = split.get('team', {})

                    starts.append({
                        'pitcher_name': pitcher_name,
                        'team': team.get('abbreviation') or team.get('name', ''),
                        'game_date': split.get('date', ''),
                        'game_pk': split.get('game', {}).get('gamePk'),
                        'ip': round(ip, 2),
                        'raw_ip': float(raw_ip),
                        'er': er,
                        'h': int(stat.get('hits', 0)),
                        'bb': int(stat.get('baseOnBalls', 0)),
                        'so': int(stat.get('strikeOuts', 0)),
                        'decision': decision,
                        'quality_start': quality_start,
                        'wasted_start': wasted_start
                    })
    except Exception:
        pass
    return starts


@st.cache_data(ttl=86400, show_spinner=False)
def get_game_by_game(year, league):
    if year not in VALID_YEARS:
        return None, "Unsupported year."

    sport_id = SPORT_IDS.get(league.lower(), 1)
    season_url = f"{BASE_URL}/stats?stats=season&group=pitching&season={year}&sportId={sport_id}&gameType=R&playerPool=ALL&limit=5000"

    try:
        resp = requests.get(season_url, timeout=30)
        resp.raise_for_status()
        stats_list = resp.json().get('stats', [])
        if not stats_list:
            return None, "No season stats returned from MLB Stats API."

        splits = stats_list[0].get('splits', [])
        starter_ids = [s['player']['id'] for s in splits if int(s.get('stat', {}).get('gamesStarted', 0)) >= 1 and 'player' in s]

        if not starter_ids:
            return None, f"No starting pitchers found for {year} {league.upper()}."

        batch_size = 100
        batches = [starter_ids[i:i + batch_size] for i in range(0, len(starter_ids), batch_size)]

        all_pitcher_starts = []
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(_fetch_people_batch, batch, year, sport_id) for batch in batches]
            for future in futures:
                all_pitcher_starts.extend(future.result())

        if not all_pitcher_starts:
            return None, "No qualifying starts (4.0+ IP) found."

        return pd.DataFrame(all_pitcher_starts), None
    except Exception as e:
        return None, str(e)


def aggregate_pitcher_season_stats(games_df, min_starts):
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
year = st.sidebar.selectbox("Season", VALID_YEARS, index=0)
league = st.sidebar.selectbox("League", ['mlb', 'triple-a', 'double-a', 'high-a', 'low-a'])
min_starts = st.sidebar.slider("Minimum Starts", 1, 15, 5)

analysis_type = st.sidebar.radio("Analysis Type", ["Wasted Starts Overview", "Worst Offenders", "Wasted Start Charts", "Player Lookup"])

if st.sidebar.button("Load Data", type="primary") or ('loaded_params' in st.session_state and st.session_state.loaded_params != (year, league)):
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
    st.dataframe(season_stats[wasted_cols].sort_values('Wasted_Starts', ascending=False), use_container_width=True, height=400)

elif analysis_type == "Worst Offenders":
    st.header("Wasted Starts Hall of Shame")

    tab1, tab2, tab3, tab4 = st.tabs(["Most Wasted Total", "Highest Wasted %", "Most QS Without Wins", "Unluckiest Pitchers"])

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
        most_qs_wasted = season_stats[season_stats['Wasted_Starts'] > 0].nlargest(15, 'Quality_Starts')[['Name', 'Team', 'Quality_Starts', 'Wasted_Starts', 'W', 'L']]
        st.dataframe(most_qs_wasted, use_container_width=True)

    with tab4:
        st.subheader("Best ERA with Most Wasted Starts")
        unlucky = season_stats[season_stats['Wasted_Starts'] >= 3].nsmallest(10, 'ERA')[['Name', 'Team', 'ERA', 'Quality_Starts', 'Wasted_Starts', 'Wasted%']]
        st.dataframe(unlucky, use_container_width=True)

elif analysis_type == "Wasted Start Charts":
    st.header("Wasted Starts Visualizations")

    tab1, tab2, tab3 = st.tabs(["Wasted Start Analysis", "Team Comparisons", "Efficiency Metrics"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig1 = px.scatter(season_stats, x='ERA', y='Wasted_Starts', hover_data=['Name', 'Team'], title='ERA vs Wasted Starts', color='Wasted%', size='Quality_Starts', labels={'Wasted_Starts': 'Wasted Starts', 'ERA': 'ERA'})
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            fig2 = px.scatter(season_stats, x='Quality_Starts', y='Wasted_Starts', hover_data=['Name', 'Team'], title='Quality Starts vs Wasted Starts', color='W', size='GS', labels={'Quality_Starts': 'Quality Starts', 'Wasted_Starts': 'Wasted Starts'})
            st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        team_stats = season_stats.groupby('Team').agg({'Quality_Starts': 'sum', 'Wasted_Starts': 'sum', 'GS': 'sum'}).reset_index()
        team_stats['Team_Wasted%'] = (team_stats['Wasted_Starts'] / team_stats['Quality_Starts'] * 100).fillna(0).round(1)

        col1, col2 = st.columns(2)
        with col1:
            fig3 = px.bar(team_stats.sort_values('Wasted_Starts', ascending=False).head(15), x='Team', y='Wasted_Starts', title='Most Wasted Starts by Team')
            st.plotly_chart(fig3, use_container_width=True)
        with col2:
            fig4 = px.bar(team_stats.sort_values('Team_Wasted%', ascending=False).head(15), x='Team', y='Team_Wasted%', title='Highest Wasted Start % by Team')
            st.plotly_chart(fig4, use_container_width=True)

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            fig5 = px.histogram(season_stats[season_stats['Wasted_Starts'] > 0], x='Wasted_Starts', nbins=15, title='Distribution of Wasted Starts')
            st.plotly_chart(fig5, use_container_width=True)
        with col2:
            fig6 = px.histogram(season_stats[season_stats['Quality_Starts'] > 0], x='Wasted%', nbins=20, title='Distribution of Wasted Start %')
            st.plotly_chart(fig6, use_container_width=True)

elif analysis_type == "Player Lookup":
    st.header("Wasted Starts Player Analysis")
    search_name = st.text_input("Search for a pitcher:", placeholder="Enter pitcher name...")

    if search_name:
        matches = season_stats[season_stats['Name'].str.contains(search_name, case=False, na=False)]

        if not matches.empty:
            st.subheader("Search Results")
            st.dataframe(matches[['Name', 'Team', 'Quality_Starts', 'Wasted_Starts', 'Wasted%', 'W', 'L', 'ERA']], use_container_width=True)

            if len(matches) == 1:
                pitcher = matches.iloc[0]
                st.subheader(f"Wasted Starts Profile: {pitcher['Name']}")

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Wasted Starts", int(pitcher['Wasted_Starts']))
                with col2:
                    st.metric("Wasted Start %", f"{pitcher['Wasted%']}%")
                with col3:
                    wasted_rank = season_stats[season_stats['Wasted_Starts'] >= pitcher['Wasted_Starts']].shape[0]
                    st.metric("Wasted Starts Rank", f"#{wasted_rank}")
                with col4:
                    efficiency = ((pitcher['Quality_Starts'] - pitcher['Wasted_Starts']) / pitcher['Quality_Starts'] * 100) if pitcher['Quality_Starts'] > 0 else 0
                    st.metric("QS Efficiency", f"{efficiency:.1f}%")

                pitcher_games = games_df[games_df['pitcher_name'] == pitcher['Name']].sort_values('game_date')
                wasted_games = pitcher_games[pitcher_games['wasted_start'] == True]

                if not wasted_games.empty:
                    st.subheader("All Wasted Starts")
                    st.dataframe(wasted_games[['game_date', 'raw_ip', 'er', 'h', 'bb', 'so', 'decision']].rename(columns={'raw_ip': 'ip'}), use_container_width=True)
                else:
                    st.info("This pitcher has no wasted starts!")
        else:
            st.warning("No pitchers found matching your search.")

    st.subheader("Wasted Starts Comparison")
    col1, col2 = st.columns(2)
    with col1:
        player1 = st.selectbox("Select Player 1", season_stats['Name'].tolist(), key="p1")
    with col2:
        player2 = st.selectbox("Select Player 2", season_stats['Name'].tolist(), key="p2")

    if player1 != player2:
        p1_stats = season_stats[season_stats['Name'] == player1].iloc[0]
        p2_stats = season_stats[season_stats['Name'] == player2].iloc[0]
        p1_eff = f"{((p1_stats['Quality_Starts'] - p1_stats['Wasted_Starts']) / p1_stats['Quality_Starts'] * 100):.1f}%" if p1_stats['Quality_Starts'] > 0 else "0%"
        p2_eff = f"{((p2_stats['Quality_Starts'] - p2_stats['Wasted_Starts']) / p2_stats['Quality_Starts'] * 100):.1f}%" if p2_stats['Quality_Starts'] > 0 else "0%"
        comparison_data = {
            'Stat': ['Quality Starts', 'Wasted Starts', 'Wasted %', 'QS Efficiency', 'Wins', 'Losses', 'ERA'],
            player1: [int(p1_stats['Quality_Starts']), int(p1_stats['Wasted_Starts']), f"{p1_stats['Wasted%']}%", p1_eff, int(p1_stats['W']), int(p1_stats['L']), p1_stats['ERA']],
            player2: [int(p2_stats['Quality_Starts']), int(p2_stats['Wasted_Starts']), f"{p2_stats['Wasted%']}%", p2_eff, int(p2_stats['W']), int(p2_stats['L']), p2_stats['ERA']]
        }
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)

st.markdown("---")
st.markdown("Tracking quality starts that didn't result in wins | Data from MLB Stats API")
