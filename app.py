from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analysis_tools.analytics import analyze, monthly_totals, summary
from analysis_tools.classifier import DATA_PATH, MODEL_PATH, load_model, train_model
from analysis_tools.parser import read_statement

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / 'data' / 'transactions.csv'
COLORS = ['#147D72', '#426A9A', '#DCA34D', '#826DB1', '#C66B64', '#779C9D', '#718096', '#A88C65', '#4E536A', '#B5BFC8']

st.set_page_config(page_title='Ledger | Transaction analysis', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
.block-container {max-width: 1450px; padding-top: 2.4rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #E3E8ED; border-radius: 10px; padding: 17px 19px;}
[data-testid="stMetricLabel"] {color: #526274;}
[data-testid="stSidebar"] {border-right: 1px solid #E3E8ED;}
[data-testid="stVerticalBlockBorderWrapper"] {background: #fff; border-radius: 10px;}
h1,h2,h3 {letter-spacing: -0.035em;}
</style>''', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_model():
    if not MODEL_PATH.exists():
        train_model(DATA_PATH, MODEL_PATH)
    return load_model()


@st.cache_data(show_spinner=False)
def process_statement(content, name, positive_is_expense, threshold, contamination):
    frame, notices = read_statement(content, name, positive_is_expense)
    result, warning = analyze(frame, get_model(), threshold, contamination)
    return result, notices, warning


def money(amount):
    return f'₹{amount:,.2f}'


def chart_style(fig, height=330):
    fig.update_layout(template='plotly_white', height=height, margin=dict(l=8, r=8, t=18, b=8),
                      font=dict(family='Arial', size=12, color='#455569'), paper_bgcolor='white',
                      plot_bgcolor='white', legend=dict(orientation='h', y=1.12, x=0))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor='#E9EEF2', zeroline=False)
    return fig


def display_rows(frame):
    table = frame[['date', 'description', 'merchant', 'category', 'amount', 'confidence', 'anomaly', 'payment_cycle']].copy()
    table['date'] = table['date'].dt.date
    return table.rename(columns={'date':'Date', 'description':'Description', 'merchant':'Merchant', 'category':'Category',
                                 'amount':'Amount', 'confidence':'Confidence', 'anomaly':'Unusual', 'payment_cycle':'Cycle'})


def transaction_table(frame):
    st.dataframe(display_rows(frame), hide_index=True, use_container_width=True,
                 column_config={'Amount': st.column_config.NumberColumn(format='₹ %.2f'),
                                'Confidence': st.column_config.ProgressColumn(min_value=0, max_value=1, format='%.2f'),
                                'Date': st.column_config.DateColumn(format='DD MMM YYYY')})


with st.sidebar:
    st.title('Ledger')
    st.caption('TRANSACTION INTELLIGENCE')
    st.divider()
    st.subheader('Statement')
    uploaded = st.file_uploader('Import a bank statement', type=['csv', 'pdf'])
    st.caption('No upload? Explore the synthetic sample statement.')
    positive = st.radio('Unsigned / signed CSV convention', ['Positive = expense', 'Positive = credit'], index=0,
                        help='Explicit debit/credit columns or DR/CR markers take precedence.') == 'Positive = expense'
    st.divider()
    st.subheader('Model settings')
    threshold = st.slider('Category confidence threshold', 0.20, 0.90, 0.45, 0.05,
                          help='Transactions below this score are left uncategorized.')
    contamination = st.slider('Expected unusual transaction share', 0.01, 0.15, 0.05, 0.01,
                              help='Isolation Forest uses this as a threshold, not a probability of fraud.')
    st.divider()
    with st.expander('Supported file formats'):
        st.write('CSV: date, description, amount, and optional type (DR/CR). Separate debit and credit columns are also supported.')
        st.write('PDF: text-based, single-line date, description, amount and DR/CR marker, optionally followed by balance. Scans are not supported.')
    st.caption('Runs locally. Statement data is not sent to an external AI service.')

name = uploaded.name if uploaded else SAMPLE.name
content = uploaded.getvalue() if uploaded else SAMPLE.read_bytes()
st.caption('FINANCE / PERSONAL ANALYTICS')
st.title('Transaction overview')
st.markdown('Review spending, understand transaction patterns and investigate unusual activity.')
try:
    with st.spinner('Analyzing statement...'):
        full, notices, warning = process_statement(content, name, positive if uploaded else True, threshold, contamination)
except Exception as exc:
    st.error(f'Could not process the statement: {exc}')
    st.stop()

st.caption(f'{"Imported statement" if uploaded else "Synthetic demo statement"}  •  {name}  •  {len(full):,} transactions  •  INR display')
for notice in notices:
    st.warning(notice)
if warning:
    st.info(warning)

with st.container(border=True):
    left, right = st.columns([1, 1])
    dates = left.date_input('Date range', value=(full['date'].min().date(), full['date'].max().date()),
                            min_value=full['date'].min().date(), max_value=full['date'].max().date())
    categories = right.multiselect('Categories', sorted(full['category'].unique()), placeholder='All categories')
if not isinstance(dates, (tuple, list)) or len(dates) != 2:
    st.info('Select a start and end date.')
    st.stop()
start, end = pd.to_datetime(dates[0]), pd.to_datetime(dates[1])
frame = full[full['date'].between(start, end)].copy()
if categories:
    frame = frame[frame['category'].isin(categories)]
if frame.empty:
    st.info('No transactions match the selected filters.')
    st.stop()
expenses = frame[frame['amount'] > 0]
stats = summary(frame)
cols = st.columns(4)
cols[0].metric('Total outflow', money(stats['expenses']))
cols[1].metric('Total inflow', money(stats['credits']))
cols[2].metric('Net cash flow', money(stats['credits'] - stats['expenses']))
cols[3].metric('Flagged transactions', stats['anomalies'], help='Unusual relative to this statement, not confirmed fraud.')

overview, transactions, review, recurring = st.tabs(['Overview', 'Transactions', 'Anomaly review', 'Recurring payments'])
with overview:
    a, b = st.columns([1.35, 1])
    with a:
        with st.container(border=True):
            st.subheader('Cash flow')
            st.caption('Monthly incoming and outgoing transactions')
            monthly = monthly_totals(frame)
            fig = go.Figure([go.Bar(x=monthly['month'], y=monthly['expenses'], name='Outflow', marker_color='#147D72'),
                             go.Bar(x=monthly['month'], y=monthly['credits'], name='Inflow', marker_color='#91B5C9')])
            fig.update_layout(barmode='group', yaxis_tickprefix='₹')
            st.plotly_chart(chart_style(fig), use_container_width=True, config={'displayModeBar':False})
    with b:
        with st.container(border=True):
            st.subheader('Spending by category')
            st.caption('Share of outgoing transactions by value')
            grouped = expenses.groupby('category', as_index=False)['amount'].sum().sort_values('amount', ascending=False)
            if grouped.empty:
                st.info('No outgoing transactions in this period.')
            else:
                fig = px.pie(grouped, names='category', values='amount', hole=0.67, color_discrete_sequence=COLORS)
                fig.update_traces(textinfo='percent', hovertemplate='%{label}<br>₹%{value:,.2f}<extra></extra>')
                fig = chart_style(fig, 330)
                fig.update_layout(legend=dict(orientation='h', y=-0.05, x=0), margin=dict(l=5,r=5,t=5,b=25))
                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar':False})
    a, b = st.columns([1.2, 1])
    with a:
        with st.container(border=True):
            st.subheader('Top merchants')
            merchants = expenses.groupby('merchant', as_index=False)['amount'].sum().nlargest(8, 'amount').sort_values('amount')
            fig = px.bar(merchants, x='amount', y='merchant', orientation='h', color_discrete_sequence=['#426A9A'])
            fig.update_layout(xaxis_tickprefix='₹', xaxis_title=None, yaxis_title=None)
            st.plotly_chart(chart_style(fig, 290), use_container_width=True, config={'displayModeBar':False})
    with b:
        with st.container(border=True):
            st.subheader('Review summary')
            st.metric('Recurring outgoing transactions', stats['recurring'])
            st.metric('Uncategorized outflow', money(expenses.loc[expenses['category']=='Uncategorized','amount'].sum()))
            st.caption('Category labels come from a classifier trained on synthetic descriptions. Review uncertain predictions before using the results.')
with transactions:
    st.subheader('Transaction ledger')
    query = st.text_input('Search by merchant or description', placeholder='e.g. Amazon')
    visible = frame[frame['description'].str.contains(query, case=False, regex=False) | frame['merchant'].str.contains(query, case=False, regex=False)] if query else frame
    transaction_table(visible.sort_values('date', ascending=False))
    st.download_button('Export filtered transactions', visible.to_csv(index=False).encode('utf-8'), 'analyzed_transactions.csv', 'text/csv')
with review:
    st.subheader('Unusual transaction review')
    st.caption('Isolation Forest evaluates outgoing transactions using amount, category-relative amount, merchant frequency and day of week. Flags are not evidence of fraud.')
    flagged = expenses[expenses['anomaly']].sort_values('anomaly_score', ascending=False)
    if flagged.empty:
        st.info('No flagged transactions in this selection.')
    else:
        fig = px.scatter(expenses, x='date', y='amount', color='anomaly', hover_data=['merchant','category'],
                         color_discrete_map={False:'#9AB7C0', True:'#C66B64'}, labels={'date':'Date','amount':'Amount','anomaly':'Flagged'})
        fig.update_layout(yaxis_tickprefix='₹')
        st.plotly_chart(chart_style(fig), use_container_width=True, config={'displayModeBar':False})
        transaction_table(flagged)
with recurring:
    st.subheader('Recurring payments')
    st.caption('Repeated payments with similar amounts and weekly, fortnightly or monthly gaps. At least three matching payments are required.')
    repeated = expenses[expenses['recurring']]
    if repeated.empty:
        st.info('No recurring payments detected in this selection.')
    else:
        groups = repeated.groupby(['merchant','payment_cycle'], as_index=False).agg(payments=('amount','size'), average_amount=('amount','mean'), total=('amount','sum'), last_payment=('date','max'))
        st.dataframe(groups, hide_index=True, use_container_width=True,
                     column_config={'average_amount': st.column_config.NumberColumn('Average payment',format='₹ %.2f'),
                                    'total': st.column_config.NumberColumn('Total',format='₹ %.2f'),
                                    'merchant':'Merchant','payment_cycle':'Cycle','payments':'Payments', 'last_payment':st.column_config.DateColumn('Last payment')})
        transaction_table(repeated.sort_values('date', ascending=False))
st.caption('Ledger is a local analysis prototype. Always verify imported statement totals and model classifications.')
