import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from prophet import Prophet
from bs4 import BeautifulSoup
import requests
import google.generativeai as genai
from urls_config import STOCK_URLS
from utils import generate_prompt
import os
import plotly.graph_objects as go
from textblob import TextBlob

# Configure Gemini API
GEMINI_API_KEY = "<placeholder>"
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-1.5-flash")

def load_csv_data(stock_name):
    """Load stock data from CSV."""
    csv_mapping = {
        "ibm": "IBM_Stock_Data.csv",
        "reliance": "reliance_daily_data.csv",
        "tesco": "TSCO_LON_stock_data.csv",
    }
    file_name = csv_mapping.get(stock_name.lower())
    if file_name and os.path.exists(file_name):
        return pd.read_csv(file_name)
    else:
        st.error(f"CSV file not found for {stock_name}")
        return None

def generate_forecast(data):
    """Generate Prophet-based forecast and interactive Plotly chart with confidence intervals."""
    try:
        data["Date"] = pd.to_datetime(data["Date"])
        df = data[["Date", "Close"]].rename(columns={"Date": "ds", "Close": "y"})
        model = Prophet()
        model.fit(df)
        future = model.make_future_dataframe(periods=7)
        forecast = model.predict(future)
        # Only show the last 7 days as forecast
        forecast_values = forecast.tail(7)
        # Plotly interactive chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["ds"], y=df["y"], mode='lines', name='Actual'))
        fig.add_trace(go.Scatter(x=forecast_values["ds"], y=forecast_values["yhat"], mode='lines+markers', name='Forecast', line=dict(color='orange')))
        fig.add_trace(go.Scatter(
            x=forecast_values["ds"].tolist() + forecast_values["ds"][::-1].tolist(),
            y=forecast_values["yhat_lower"].tolist() + forecast_values["yhat_upper"][::-1].tolist(),
            fill='toself',
            fillcolor='rgba(255,165,0,0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            hoverinfo="skip",
            showlegend=True,
            name='Confidence Interval'
        ))
        fig.update_layout(title="Time Series Forecast (Interactive)", xaxis_title="Date", yaxis_title="Close Price")
        st.plotly_chart(fig, use_container_width=True)
        # Show confidence interval values
        st.markdown("**Forecast Confidence Intervals:**")
        st.dataframe(forecast_values[["ds", "yhat_lower", "yhat_upper"]])
    except Exception as e:
        st.error(f"Error generating forecast: {e}")

def generate_weekly_forecast(data):
    """Generate Prophet-based weekly forecast and plot."""
    try:
        data["Date"] = pd.to_datetime(data["Date"])
        data.set_index("Date", inplace=True)
        weekly = data["Close"].resample('W').last().reset_index()
        df = weekly.rename(columns={"Date": "ds", "Close": "y"})
        model = Prophet()
        model.fit(df)
        future = model.make_future_dataframe(periods=4, freq='W')
        forecast = model.predict(future)
        forecast_values = forecast.tail(4)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(df["ds"], df["y"], label="Actual (Weekly)")
        ax.plot(forecast_values["ds"], forecast_values["yhat"], label="Forecast (Next 4 Weeks)", color="orange", marker='o')
        ax.fill_between(forecast_values["ds"], forecast_values["yhat_lower"], forecast_values["yhat_upper"], color='orange', alpha=0.2, label='Confidence Interval')
        ax.set_title("Weekly Closing Price Forecast")
        ax.set_xlabel("Date")
        ax.set_ylabel("Close Price")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        fig.autofmt_xdate()
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Error generating weekly forecast: {e}")

def generate_monthly_forecast(data):
    """Generate Prophet-based monthly forecast and plot."""
    try:
        data["Date"] = pd.to_datetime(data["Date"])
        data.set_index("Date", inplace=True)
        monthly = data["Close"].resample('M').last().reset_index()
        df = monthly.rename(columns={"Date": "ds", "Close": "y"})
        model = Prophet()
        model.fit(df)
        future = model.make_future_dataframe(periods=4, freq='M')
        forecast = model.predict(future)
        forecast_values = forecast.tail(4)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(df["ds"], df["y"], label="Actual (Monthly)")
        ax.plot(forecast_values["ds"], forecast_values["yhat"], label="Forecast (Next 4 Months)", color="green", marker='o')
        ax.fill_between(forecast_values["ds"], forecast_values["yhat_lower"], forecast_values["yhat_upper"], color='green', alpha=0.2, label='Confidence Interval')
        ax.set_title("Monthly Closing Price Forecast")
        ax.set_xlabel("Date")
        ax.set_ylabel("Close Price")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        fig.autofmt_xdate()
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Error generating monthly forecast: {e}")

def plot_monthly_for_year_interactive(data, year=2025):
    """Plot interactive monthly close prices for a specific year, x-axis as months."""
    data["Date"] = pd.to_datetime(data["Date"])
    data["Year"] = data["Date"].dt.year
    data["Month"] = data["Date"].dt.strftime('%b')
    if year not in data["Year"].unique():
        year = data["Year"].max()  # fallback to latest year
    year_data = data[data["Year"] == year]
    monthly = year_data.groupby("Month")["Close"].mean()
    months_order = [pd.Timestamp(f'{year}-{i:02d}-01').strftime('%b') for i in range(1,13)]
    monthly = monthly.reindex(months_order)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=monthly.index, y=monthly.values, mode='lines+markers', line=dict(color='#3a0ca3'), name='Monthly Avg'))
    fig.update_layout(title=f"Monthly Close Price Trend for {year}", xaxis_title="Month", yaxis_title="Average Close Price", template="simple_white")
    st.plotly_chart(fig, use_container_width=True)
    # Insights under the graph
    st.markdown(
        """
        <div style='color:#555; font-size:1.01rem; margin-bottom:1.5rem;'>
        <b>Insight:</b> This chart shows the average closing price for each month in the selected year. Use it to spot seasonal trends or monthly volatility.<br>
        <b>Tip:</b> Hover over points for exact values and compare months to identify best/worst periods.
        </div>
        """,
        unsafe_allow_html=True
    )

def plot_weekly_trend(data):
    """Plot average close price for each weekday (Mon-Sun) across all data."""
    data["Date"] = pd.to_datetime(data["Date"])
    data["Weekday"] = data["Date"].dt.day_name()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekly_avg = data.groupby("Weekday")["Close"].mean().reindex(weekday_order)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(weekly_avg.index, weekly_avg.values, color='#2575fc')
    ax.set_title("Average Close Price by Weekday (All Data)")
    ax.set_xlabel("Weekday")
    ax.set_ylabel("Average Close Price")
    plt.xticks(rotation=30, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    st.pyplot(fig)

def extract_text_and_images_from_url(url):
    """Extract text and images from a webpage URL."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        
        # Extract visible text
        for script in soup(["script", "style"]):
            script.decompose()
        text = soup.get_text(separator="\n")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        extracted_text = "\n".join(lines)
        
        # Extract image URLs
        images = []
        for img_tag in soup.find_all("img"):
            img_url = img_tag.get("src")
            if img_url and img_url.startswith(("http:", "https:")):
                images.append(img_url)
        
        return extracted_text, images
    except Exception as e:
        st.error(f"Error fetching or parsing webpage: {e}")
        return "", []

def call_llm(prompt):
    """Generate response using Gemini LLM."""
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        st.error(f"Error calling Gemini API: {e}")
        return f"Error: {e}"

def generate_possible_questions(context, n=5):
    """Generate possible questions based on extracted content using Gemini."""
    # Truncate context to avoid overloading the model
    context = context[:1000]
    prompt = (
        f"Based on the following extracted content, suggest {n} specific and insightful questions a user might ask to better understand or analyze the information.\n"
        f"Content:\n{context}\nQuestions:"
    )
    try:
        response = model.generate_content(prompt)
        # Split into lines and clean up
        questions = [q.strip('- ').strip() for q in response.text.split('\n') if q.strip()]
        # Filter out empty and non-question lines
        questions = [q for q in questions if q.endswith('?')]
        if not questions:
            # Fallback example questions
            questions = [
                "What are the key points mentioned in the content?",
                "Are there any recent updates or news?",
                "How does this information impact the stock?",
                "What are the main challenges discussed?",
                "What is the outlook or forecast based on this content?"
            ]
        return questions[:n]
    except Exception as e:
        st.error(f"Error generating possible questions: {e}")
        # Fallback example questions
        return [
            "What are the key points mentioned in the content?",
            "Are there any recent updates or news?",
            "How does this information impact the stock?",
            "What are the main challenges discussed?",
            "What is the outlook or forecast based on this content?"
        ][:n]

# Sentiment analysis function
def analyze_sentiment(text):
    """Return sentiment polarity and subjectivity."""
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    if polarity > 0.1:
        sentiment = "Positive"
    elif polarity < -0.1:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"
    return sentiment, polarity, subjectivity

# Streamlit App
st.title("STOCKBOT: Analyze, Forecast & Explore Stock News with AI")
st.markdown(
    """
    <div style='font-size:1.1rem; color:#444; margin-bottom:1.5rem;'>
    <b>Welcome to STOCKBOT!</b> This application empowers you to:
    <ul>
        <li>Analyze historical stock data and visualize trends (daily, monthly, weekly)</li>
        <li>Get AI-powered forecasts for stock prices</li>
        <li>Explore news and articles about your favorite stocks</li>
        <li>Ask questions about extracted news content and get instant AI answers</li>
    </ul>
    Your one-stop destination for smart, interactive stock analysis and news insights.
    </div>
    """,
    unsafe_allow_html=True
)

# Step 1: Select Stock
stock_name = st.selectbox("Choose a stock", options=["IBM", "Reliance", "Tesco"])
csv_data = load_csv_data(stock_name)

if csv_data is not None:
    st.subheader("Sample Data")
    st.dataframe(csv_data.head())

    # Step 2: Generate Forecast
    st.subheader("Forecasted Stock Prices (Daily)")
    generate_forecast(csv_data.copy())
    # Insights under the forecast graph
    st.markdown(
        """
        <div style='color:#555; font-size:1.01rem; margin-bottom:1.5rem;'>
        <b>Insight:</b> The orange band shows the confidence interval for each forecasted value. This means the model is statistically confident the true price will fall within this range.<br>
        <b>Tip:</b> A wider band means more uncertainty. Use this to gauge the reliability of the forecast for each day.
        </div>
        """,
        unsafe_allow_html=True
    )

    # LLM-based Buy/Sell/Hold Recommendation
    st.subheader("AI Recommendation: Buy, Sell, or Hold?")
    # Prepare context for LLM: use last 14 days actual + 7 days forecast
    try:
        data = csv_data.copy()
        data["Date"] = pd.to_datetime(data["Date"])
        df = data[["Date", "Close"]].rename(columns={"Date": "ds", "Close": "y"})
        model_p = Prophet()
        model_p.fit(df)
        future = model_p.make_future_dataframe(periods=7)
        forecast = model_p.predict(future)
        # Get last 14 days actual and 7 days forecast
        last_actual = df.tail(14)
        forecast_values = forecast.tail(7)
        # Prepare a summary table for the LLM
        summary = "Recent Actuals:\n" + last_actual.to_string(index=False) + "\n\nForecast:\n" + forecast_values[["ds", "yhat", "yhat_lower", "yhat_upper"]].to_string(index=False)
        prompt = (
            f"You are a financial analyst. Based on the following recent actual and forecasted stock prices (with confidence intervals), provide a clear recommendation: Should a user BUY, SELL, or HOLD this stock?\n"
            f"Explain your reasoning in 2-3 sentences, considering the trend and uncertainty.\n"
            f"If the forecast shows a strong upward trend, suggest BUY. If downward, suggest SELL. If uncertain or flat, suggest HOLD.\n"
            f"\n{summary}\n\nRecommendation (Buy/Sell/Hold) and Reasoning:"
        )
        with st.spinner("AI is analyzing the forecast and preparing a recommendation..."):
            ai_recommendation = call_llm(prompt)
        st.markdown(f"**{ai_recommendation}**")
    except Exception as e:
        st.error(f"Could not generate AI recommendation: {e}")

    # Step 2d: Monthly Trend for a Year (interactive)
    st.subheader("Monthly Trend for a Specific Year")
    plot_monthly_for_year_interactive(csv_data.copy(), year=2025)

# Step 3: Chatbot for Q&A with Images
st.header("Ask Me Anything About This Stock!")

stock_key = stock_name.lower()

if stock_key in STOCK_URLS:
    sources = list(STOCK_URLS[stock_key].keys())
    source_img = st.radio("Select a source", options=sources, horizontal=True, key="source_radio_img")

    if "url_content" not in st.session_state:
        st.session_state.url_content = ""
    if "url_images" not in st.session_state:
        st.session_state.url_images = []

    if st.button("Load URL", key="load_url_img"):
        url = STOCK_URLS[stock_key][source_img]
        with st.spinner("Extracting content from URL..."):
            content, images = extract_text_and_images_from_url(url)
        st.session_state.url_content = content
        st.session_state.url_images = images
        # Generate possible questions
        with st.spinner("Generating possible questions..."):
            st.session_state.possible_questions = generate_possible_questions(content)
    if st.session_state.get("url_content", ""):
        # Sentiment analysis on extracted news
        sentiment, polarity, subjectivity = analyze_sentiment(st.session_state.url_content)
        st.markdown(f"**News Sentiment:** {sentiment} (Polarity: {polarity:.2f}, Subjectivity: {subjectivity:.2f})")
        st.markdown(
            '''
            <div style='color:#888; font-size:0.98rem; margin-bottom:1.2rem;'>
            <b>Polarity</b> ranges from -1 (negative) to +1 (positive) and shows the overall tone.<br>
            <b>Subjectivity</b> ranges from 0 (factual) to 1 (opinionated) and shows how much of the text is opinion vs. fact.
            </div>
            ''',
            unsafe_allow_html=True
        )
        # Show possible questions as buttons
        possible_questions = st.session_state.get("possible_questions", [])
        # Debug output
        st.write("**[DEBUG] Generated Questions:**", possible_questions)
        # Always show some starter questions if none generated
        if not possible_questions:
            possible_questions = [
                "What is the latest news about this stock?",
                "How has the stock performed recently?",
                "Are there any risks mentioned?",
                "What is the outlook for this company?",
                "Summarize the main points from the article."
            ]
        st.markdown("**Suggested Questions:**")
        cols = st.columns(len(possible_questions))
        for i, q in enumerate(possible_questions):
            if cols[i].button(q, key=f"suggested_q_{i}"):
                st.session_state["user_question_img"] = q
        # User Question
        user_question = st.text_input("Enter your question:", value=st.session_state.get("user_question_img", ""), key="user_question_img")
        if user_question:
            with st.spinner("Generating response..."):
                prompt = generate_prompt(st.session_state.url_content, user_question)
                answer = call_llm(prompt)
            st.markdown(f"**Answer:** {answer}")

            # Display Images only after answer
            images = st.session_state.get("url_images", [])
            if images:
                st.subheader("Extracted Images")
                for img_url in images:
                    st.image(img_url, caption=img_url, use_column_width=True)
    else:
        st.info("Click 'Load URL' to extract content and images.")
else:
    st.error(f"No URL found for stock: {stock_name}")

st.markdown(
    '''
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;600;700&display=swap');
    html, body, [class*="css"]  {
        font-family: 'Montserrat', 'Inter', 'Segoe UI', Arial, sans-serif;
        background: linear-gradient(135deg, #f8fafc 0%, #e0e7ef 100%) !important;
        color: #232946;
    }
    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2.5rem;
        border-radius: 32px;
        background: #fff;
        box-shadow: 0 2px 16px rgba(80, 80, 120, 0.07);
        margin-bottom: 2.5rem;
        max-width: 900px;
    }
    h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #3a0ca3;
        font-family: 'Montserrat', 'Inter', 'Segoe UI', Arial, sans-serif;
        font-weight: 700;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }
    .stButton>button {
        background: linear-gradient(90deg, #3a0ca3 0%, #4361ee 100%);
        color: white;
        border-radius: 12px;
        border: none;
        font-weight: 600;
        font-size: 1.08rem;
        padding: 0.6rem 2rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 8px rgba(80, 80, 120, 0.08);
        transition: background 0.2s, box-shadow 0.2s;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #4361ee 0%, #3a0ca3 100%);
        box-shadow: 0 4px 16px rgba(80, 80, 120, 0.12);
    }
    .stDataFrame, .stTable {
        border-radius: 14px !important;
        overflow: hidden !important;
        box-shadow: 0 2px 12px rgba(80, 80, 120, 0.06);
        margin-bottom: 1.5rem;
    }
    .stTextInput>div>input, .stTextArea>div>textarea {
        border-radius: 10px;
        border: 1.5px solid #e0e7ef;
        padding: 0.5rem 1rem;
        font-size: 1.08rem;
        background: #f8fafc;
        margin-bottom: 0.5rem;
    }
    .stRadio>div>label {
        font-size: 1.08rem;
        font-weight: 500;
        color: #232946;
    }
    .stImage>img {
        border-radius: 12px;
        box-shadow: 0 2px 12px rgba(80, 80, 120, 0.08);
    }
    .stMarkdown ul {
        margin-left: 1.2rem;
    }
    .stMarkdown {
        font-size: 1.09rem;
    }
    .stSpinner {
        color: #4361ee !important;
    }
    .stSubheader, .stHeader {
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    </style>
    ''',
    unsafe_allow_html=True
)
