# 🏙️ Enhanced Smart Waste Management Dashboard with Search Functionality

# Complete Implementation with Google Maps-like 3D Controls + Zoom-Responsive Bars + Advanced Search

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import json
import time
import warnings
import io
import math
import re

# Advanced 3D imports
try:
    import pydeck as pdk
    HAS_PYDECK = True
except ImportError:
    HAS_PYDECK = False

try:
    import folium
    from streamlit_folium import st_folium
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

try:
    from sklearn.ensemble import RandomForestRegressor, IsolationForest
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

warnings.filterwarnings('ignore')

# ===== PAGE CONFIGURATION =====
st.set_page_config(
    page_title="🏙️ Enhanced Smart Waste Management Dashboard",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== SESSION STATE =====
def init_session_state():
    """Initialize all session state variables"""
    defaults = {
        'theme': 'light',
        'view_mode': 'website',
        'data_loaded': False,
        'df': None,
        'filtered_df': None,  # New: for search results
        'search_query': '',   # New: for search functionality
        'ml_model': None,
        'auto_refresh': False,
        'real_time_mode': False,
        'alerts_enabled': True,
        'user_role': 'admin',
        'map_view_type': 'rectangular_bars',
        'zoom_level': 10,
        'map_center_lat': 19.1759,
        'map_center_lon': 72.8801,
        'pitch': 45,
        'bearing': 0
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

# ===== SEARCH FUNCTIONALITY =====
def create_search_interface():
    """Create enhanced search interface"""
    st.sidebar.markdown("### 🔍 Search & Filter")
    
    # Main search box
    search_query = st.sidebar.text_input(
        "🔎 Search Communities",
        value=st.session_state.search_query,
        placeholder="Search by Community, City, Pincode...",
        help="Search across Community names, Cities, and Pincodes"
    )
    
    # Update session state
    if search_query != st.session_state.search_query:
        st.session_state.search_query = search_query
    
    # Advanced search options
    with st.sidebar.expander("🎛️ Advanced Search Options"):
        col1, col2 = st.columns(2)
        
        with col1:
            city_filter = st.selectbox(
                "Filter by City:",
                ["All Cities"] + (list(st.session_state.df['City'].unique()) if st.session_state.df is not None else []),
                key="city_filter"
            )
        
        with col2:
            status_filter = st.selectbox(
                "Collection Status:",
                ["All Status", "Critical", "High", "Medium", "Low", "None"],
                key="status_filter"
            )
        
        # Waste range filter
        if st.session_state.df is not None:
            max_waste = int(st.session_state.df['Total Kgs in Jul 2025'].max())
            waste_range = st.slider(
                "Waste Range (kg):",
                0, max_waste,
                (0, max_waste),
                key="waste_range"
            )
        else:
            waste_range = (0, 1000)
        
        # Household range filter
        if st.session_state.df is not None:
            max_households = int(st.session_state.df['Total Households'].max())
            household_range = st.slider(
                "Household Range:",
                0, max_households,
                (0, max_households),
                key="household_range"
            )
        else:
            household_range = (0, 200)
    
    # Clear search button
    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("🗑️ Clear Search", key="clear_search"):
            st.session_state.search_query = ""
            st.rerun()
    
    with col2:
        if st.button("🔄 Reset Filters", key="reset_filters"):
            st.session_state.search_query = ""
            # Reset selectbox values by rerunning
            st.rerun()
    
    return {
        'search_query': search_query,
        'city_filter': city_filter,
        'status_filter': status_filter,
        'waste_range': waste_range,
        'household_range': household_range
    }

def perform_search(df, search_params):
    """Perform comprehensive search and filtering"""
    if df is None or len(df) == 0:
        return df
    
    filtered_df = df.copy()
    
    # Text search across multiple columns
    if search_params['search_query']:
        query = search_params['search_query'].lower().strip()
        
        # Create search mask for multiple columns
        search_mask = (
            filtered_df['Community'].str.lower().str.contains(query, na=False) |
            filtered_df['City'].str.lower().str.contains(query, na=False) |
            filtered_df['Pincode'].astype(str).str.contains(query, na=False)
        )
        
        # Apply search mask
        filtered_df = filtered_df[search_mask]
    
    # City filter
    if search_params['city_filter'] != "All Cities":
        filtered_df = filtered_df[filtered_df['City'] == search_params['city_filter']]
    
    # Status filter
    if search_params['status_filter'] != "All Status":
        filtered_df = filtered_df[filtered_df['Collection_Status'] == search_params['status_filter']]
    
    # Waste range filter
    filtered_df = filtered_df[
        (filtered_df['Total Kgs in Jul 2025'] >= search_params['waste_range'][0]) &
        (filtered_df['Total Kgs in Jul 2025'] <= search_params['waste_range'][1])
    ]
    
    # Household range filter
    filtered_df = filtered_df[
        (filtered_df['Total Households'] >= search_params['household_range'][0]) &
        (filtered_df['Total Households'] <= search_params['household_range'][1])
    ]
    
    return filtered_df

def display_search_results(original_df, filtered_df, search_params):
    """Display search results summary"""
    if original_df is None:
        return
    
    total_records = len(original_df)
    filtered_records = len(filtered_df)
    
    # Search results header
    if search_params['search_query'] or search_params['city_filter'] != "All Cities" or search_params['status_filter'] != "All Status":
        st.markdown("### 🔍 Search Results")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Found Communities", filtered_records, f"of {total_records}")
        
        with col2:
            cities_found = filtered_df['City'].nunique() if len(filtered_df) > 0 else 0
            st.metric("Cities Found", cities_found)
        
        with col3:
            total_waste_found = filtered_df['Total Kgs in Jul 2025'].sum() if len(filtered_df) > 0 else 0
            st.metric("Total Waste Found", f"{total_waste_found:,.0f} kg")
        
        with col4:
            if search_params['search_query']:
                st.markdown(f"**Search Query:** `{search_params['search_query']}`")
            else:
                st.markdown("**Filter Applied** ✅")
        
        # Show search results table if there are results
        if len(filtered_df) > 0:
            with st.expander(f"📋 View {filtered_records} Search Results"):
                display_df = filtered_df[['City', 'Community', 'Pincode', 'Total Households', 
                                        'Total Kgs in Jul 2025', 'Collection_Status']].copy()
                display_df = display_df.rename(columns={
                    'Total Kgs in Jul 2025': 'Waste (kg)',
                    'Total Households': 'Households'
                })
                st.dataframe(display_df, use_container_width=True, height=300)
        else:
            st.warning("🔍 No results found. Try adjusting your search criteria.")
    
    return filtered_records

# ===== ENHANCED CSS =====
def load_custom_css():
    """Load custom CSS for enhanced styling"""
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    
    .search-results {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .search-highlight {
        background-color: yellow;
        padding: 2px;
        border-radius: 3px;
    }
    
    /* Custom search box styling */
    .stTextInput > div > div > input {
        border: 2px solid #667eea;
        border-radius: 8px;
    }
    
    .stSelectbox > div > div > select {
        border: 1px solid #667eea;
        border-radius: 8px;
    }
    </style>
    """, unsafe_allow_html=True)

# ===== VIEW MODE SELECTOR =====
def create_view_mode_selector():
    """Create view mode toggle between Maps and Website"""
    st.sidebar.markdown("### 🎛️ View Mode")
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        if st.button("🗺️ Maps View", key="maps_btn"):
            st.session_state.view_mode = 'maps'
            st.rerun()
    
    with col2:
        if st.button("📊 Website View", key="website_btn"):
            st.session_state.view_mode = 'website'
            st.rerun()
    
    # Show current mode
    mode_indicator = "🗺️ Maps" if st.session_state.view_mode == 'maps' else "📊 Website"
    st.sidebar.markdown(f"**Current Mode:** {mode_indicator}")
    
    return st.session_state.view_mode

# ===== ZOOM-RESPONSIVE BAR CALCULATIONS =====
def calculate_zoom_responsive_dimensions(zoom_level, base_width=50, base_height_scale=20):
    """Calculate responsive bar dimensions based on zoom level"""
    if zoom_level >= 15:
        width_multiplier = 0.3
        height_scale = base_height_scale * 0.8
    elif zoom_level >= 12:
        width_multiplier = 0.5
        height_scale = base_height_scale * 1.0
    elif zoom_level >= 9:
        width_multiplier = 0.8
        height_scale = base_height_scale * 1.5
    else:
        width_multiplier = 1.2
        height_scale = base_height_scale * 2.0
    
    responsive_width = base_width * width_multiplier
    return {
        'bar_width': responsive_width,
        'elevation_scale': height_scale,
        'radius': responsive_width * 0.8
    }

# ===== RECTANGULAR BAR 3D VISUALIZATION FUNCTIONS =====
def create_rectangular_bar_geometry(lat, lon, width_meters, height):
    """Create rectangular bar geometry for 3D visualization"""
    width_deg = width_meters / 111000
    half_width = width_deg / 2
    
    coordinates = [
        [lon - half_width, lat - half_width],
        [lon + half_width, lat - half_width],
        [lon + half_width, lat + half_width],
        [lon - half_width, lat + half_width],
        [lon - half_width, lat - half_width]
    ]
    
    return {
        "type": "Polygon",
        "coordinates": [coordinates]
    }

def create_rectangular_bars_data(df, bar_width_meters=50):
    """Convert dataframe to rectangular bars data for GeoJsonLayer"""
    rectangular_data = []
    
    for _, row in df.iterrows():
        if row['Total Kgs in Jul 2025'] > 0:
            geometry = create_rectangular_bar_geometry(
                row['Latitude'],
                row['Longitude'],
                bar_width_meters,
                row['Total Kgs in Jul 2025']
            )
            
            feature = {
                "type": "Feature",
                "geometry": geometry,
                "properties": {
                    "Community": row['Community'],
                    "City": row['City'],
                    "Total_Kgs": row['Total Kgs in Jul 2025'],
                    "Total_Households": row['Total Households'],
                    "Collection_Status": row['Collection_Status'],
                    "Tonnage": row.get('Tonnage', 0),
                    "CO2_Averted": row.get('CO2 Kgs Averted', 0),
                    "Households_Participation": row.get('Households Participation', 0),
                    "Segregation_Compliance": row.get('Segregation Compliace%', 0),
                    "Color": row.get('Color', [128, 128, 128, 120]),
                    "elevation": row['Total Kgs in Jul 2025']
                }
            }
            rectangular_data.append(feature)
    
    return {
        "type": "FeatureCollection",
        "features": rectangular_data
    }

def create_rectangular_bars_layer(df, elevation_scale=20, bar_width_meters=50):
    """Create PyDeck GeoJsonLayer with extruded rectangular bars"""
    if len(df) == 0 or not HAS_PYDECK:
        return None
    
    geojson_data = create_rectangular_bars_data(df, bar_width_meters)
    
    if not geojson_data["features"]:
        return None
    
    layer = pdk.Layer(
        'GeoJsonLayer',
        data=geojson_data,
        get_elevation='properties.elevation',
        get_fill_color='properties.Color',
        get_line_color=[255, 255, 255, 100],
        elevation_scale=elevation_scale,
        extruded=True,
        wireframe=True,
        filled=True,
        pickable=True,
        auto_highlight=True,
        line_width_min_pixels=1,
        opacity=0.8
    )
    
    return layer

def create_advanced_3d_deck(df, layers, view_state_params=None):
    """Create advanced PyDeck visualization with Google Maps-like controls"""
    if len(df) == 0 or not HAS_PYDECK:
        return None
    
    if view_state_params is None:
        view_state_params = {
            'longitude': st.session_state.map_center_lon,
            'latitude': st.session_state.map_center_lat,
            'zoom': st.session_state.zoom_level,
            'pitch': st.session_state.pitch,
            'bearing': st.session_state.bearing
        }
    
    tooltip_html = """
    <b>{Community}</b><br/>
    City: {City}<br/>
    Waste: {Total_Kgs} kg<br/>
    Households: {Total_Households}<br/>
    Tonnage: {Tonnage}<br/>
    CO2 Averted: {CO2_Averted} kg<br/>
    Participation: {Households_Participation}%<br/>
    Compliance: {Segregation_Compliance}%<br/>
    Status: {Collection_Status}
    """
    
    deck = pdk.Deck(
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        layers=layers,
        initial_view_state=pdk.ViewState(**view_state_params),
        tooltip={
            'html': tooltip_html,
            'style': {
                'backgroundColor': 'rgba(0,0,0,0.8)',
                'color': 'white',
                'border': '1px solid white',
                'borderRadius': '8px',
                'padding': '10px',
                'fontSize': '12px'
            }
        },
        parameters={
            'light_settings': {
                'lightsPosition': [-74.05, 40.7, 8000, -73.5, 41, 5000],
                'ambientRatio': 0.05,
                'diffuseRatio': 0.6,
                'specularRatio': 0.8,
                'lightsStrength': [2.0, 0.0, 0.8, 0.0],
                'numberOfLights': 2
            }
        }
    )
    
    return deck

# ===== MAP CONTROLS =====
def create_map_controls():
    """Create interactive map controls"""
    st.sidebar.markdown("### 🎮 Map Controls")
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        zoom = st.slider("🔍 Zoom Level", 1, 20, st.session_state.zoom_level, key="zoom_slider")
        pitch = st.slider("📐 Tilt Angle", 0, 80, st.session_state.pitch, key="pitch_slider")
    
    with col2:
        bearing = st.slider("🧭 Rotation", 0, 360, st.session_state.bearing, key="bearing_slider")
    
    # Update session state
    st.session_state.zoom_level = zoom
    st.session_state.pitch = pitch
    st.session_state.bearing = bearing
    
    # Quick view presets
    st.sidebar.markdown("#### 🎯 Quick Views")
    col1, col2, col3 = st.sidebar.columns(3)
    
    with col1:
        if st.button("🏠 Top View", key="top_view"):
            st.session_state.pitch = 0
            st.session_state.bearing = 0
            st.rerun()
    
    with col2:
        if st.button("📱 Side View", key="side_view"):
            st.session_state.pitch = 60
            st.session_state.bearing = 45
            st.rerun()
    
    with col3:
        if st.button("🌍 Orbit View", key="orbit_view"):
            st.session_state.pitch = 45
            st.session_state.bearing = (st.session_state.bearing + 45) % 360
            st.rerun()
    
    # Reset controls
    if st.sidebar.button("🔄 Reset View", key="reset_view"):
        st.session_state.zoom_level = 10
        st.session_state.pitch = 45
        st.session_state.bearing = 0
        st.rerun()
    
    return {
        'zoom': zoom,
        'pitch': pitch,
        'bearing': bearing
    }

# ===== REAL SAMPLE DATA =====
def create_real_sample_data():
    """Load the actual sample data with new metrics"""
    data = [
        {"City": "Malad P-East", "Community": "Amrapali", "Latitude": 19.1758892, "Longitude": 72.8801895, "Pincode": 400079, "Total Households": 25, "Total Kgs in Jul 2025": 0, "Tonnage": 10, "CO2 Kgs Averted": 4000, "Households Participation": 10, "Segregation Compliace%": 56},
        {"City": "Malad P-East", "Community": "Chaitanya", "Latitude": 19.1719219, "Longitude": 72.8820646, "Pincode": 400069, "Total Households": 52, "Total Kgs in Jul 2025": 0, "Tonnage": 10, "CO2 Kgs Averted": 4000, "Households Participation": 10, "Segregation Compliace%": 56},
        {"City": "Malad P-East", "Community": "Girnar", "Latitude": 19.1728255, "Longitude": 72.8800865, "Pincode": 400066, "Total Households": 36, "Total Kgs in Jul 2025": 48, "Tonnage": 14.8, "CO2 Kgs Averted": 5920, "Households Participation": 14.8, "Segregation Compliace%": 58.88},
        {"City": "Malad P-East", "Community": "Harmony", "Latitude": 19.1691566, "Longitude": 72.8814445, "Pincode": 400079, "Total Households": 30, "Total Kgs in Jul 2025": 24, "Tonnage": 12.4, "CO2 Kgs Averted": 4960, "Households Participation": 12.4, "Segregation Compliace%": 57.44},
        {"City": "Malad P-East", "Community": "Maitreyee", "Latitude": 19.1751654, "Longitude": 72.8813227, "Pincode": 400079, "Total Households": 77, "Total Kgs in Jul 2025": 48, "Tonnage": 14.8, "CO2 Kgs Averted": 5920, "Households Participation": 14.8, "Segregation Compliace%": 58.88},
        {"City": "Malad P-East", "Community": "Mamta", "Latitude": 19.1767443, "Longitude": 72.8788171, "Pincode": 400079, "Total Households": 24, "Total Kgs in Jul 2025": 43, "Tonnage": 14.3, "CO2 Kgs Averted": 5720, "Households Participation": 14.3, "Segregation Compliace%": 58.58},
        {"City": "Malad P-East", "Community": "Mantri Park", "Latitude": 19.1692779, "Longitude": 72.8810874, "Pincode": 400065, "Total Households": 102, "Total Kgs in Jul 2025": 616, "Tonnage": 71.6, "CO2 Kgs Averted": 28640, "Households Participation": 71.6, "Segregation Compliace%": 92.96},
        {"City": "Malad P-East", "Community": "Mantri Serene", "Latitude": 19.1679463, "Longitude": 72.8815347, "Pincode": 400079, "Total Households": 12, "Total Kgs in Jul 2025": 60, "Tonnage": 16, "CO2 Kgs Averted": 6400, "Households Participation": 16, "Segregation Compliace%": 59.6},
        {"City": "Mangaon", "Community": "Aadi", "Latitude": 18.3032234, "Longitude": 73.2118427, "Pincode": 402103, "Total Households": 12, "Total Kgs in Jul 2025": 0, "Tonnage": 10, "CO2 Kgs Averted": 4000, "Households Participation": 10, "Segregation Compliace%": 56},
        {"City": "Mangaon", "Community": "Bhuvan Adiwasiwadi", "Latitude": 18.3606295, "Longitude": 73.199676, "Pincode": 402112, "Total Households": 25, "Total Kgs in Jul 2025": 13, "Tonnage": 11.3, "CO2 Kgs Averted": 4520, "Households Participation": 11.3, "Segregation Compliace%": 56.78},
        {"City": "Tala", "Community": "Barpe", "Latitude": 18.3606295, "Longitude": 73.199676, "Pincode": 402111, "Total Households": 21, "Total Kgs in Jul 2025": 36, "Tonnage": 13.6, "CO2 Kgs Averted": 5440, "Households Participation": 13.6, "Segregation Compliace%": 58.16},
        {"City": "Tala", "Community": "Girne", "Latitude": 18.3203781, "Longitude": 73.1019389, "Pincode": 402111, "Total Households": 40, "Total Kgs in Jul 2025": 12, "Tonnage": 11.2, "CO2 Kgs Averted": 4480, "Households Participation": 11.2, "Segregation Compliace%": 56.72}
    ]
    
    df = pd.DataFrame(data)
    return df

# ===== DATA PROCESSING =====
def process_data(df):
    """Process and add derived metrics to dataframe"""
    if df is None or len(df) == 0:
        return df
    
    # Ensure required columns exist
    required_cols = ['City', 'Community', 'Latitude', 'Longitude', 'Total Households', 'Total Kgs in Jul 2025']
    for col in required_cols:
        if col not in df.columns:
            st.error(f"Missing required column: {col}")
            return None
    
    # Convert to numeric
    df['Total Households'] = pd.to_numeric(df['Total Households'], errors='coerce').fillna(0)
    df['Total Kgs in Jul 2025'] = pd.to_numeric(df['Total Kgs in Jul 2025'], errors='coerce').fillna(0)
    df['Latitude'] = pd.to_numeric(df['Latitude'], errors='coerce')
    df['Longitude'] = pd.to_numeric(df['Longitude'], errors='coerce')
    
    # Process new metric columns if they exist
    if 'Tonnage' in df.columns:
        df['Tonnage'] = pd.to_numeric(df['Tonnage'], errors='coerce').fillna(0)
    if 'CO2 Kgs Averted' in df.columns:
        df['CO2 Kgs Averted'] = pd.to_numeric(df['CO2 Kgs Averted'], errors='coerce').fillna(0)
    if 'Households Participation' in df.columns:
        df['Households Participation'] = pd.to_numeric(df['Households Participation'], errors='coerce').fillna(0)
    if 'Segregation Compliace%' in df.columns:
        df['Segregation Compliace%'] = pd.to_numeric(df['Segregation Compliace%'], errors='coerce').fillna(0)
    
    # Add derived metrics
    df['Waste_Per_Household'] = df.apply(
        lambda row: row['Total Kgs in Jul 2025'] / row['Total Households'] if row['Total Households'] > 0 else 0,
        axis=1
    )
    
    # Collection status based on waste levels
    df['Collection_Status'] = df['Total Kgs in Jul 2025'].apply(
        lambda x: 'Critical' if x > 300 else 'High' if x > 100 else 'Medium' if x > 25 else 'Low' if x > 0 else 'None'
    )
    
    # Color coding for visualizations
    if 'Segregation Compliace%' in df.columns:
        df['Color'] = df['Segregation Compliace%'].apply(
            lambda x: [34, 139, 34, 200] if x > 80 else 
                     [255, 215, 0, 180] if x > 60 else 
                     [255, 140, 0, 160] if x > 40 else 
                     [220, 20, 60, 200]
        )
    else:
        df['Color'] = df['Total Kgs in Jul 2025'].apply(
            lambda x: [220, 20, 60, 200] if x > 300 else 
                     [255, 69, 0, 180] if x > 100 else 
                     [255, 140, 0, 160] if x > 25 else 
                     [50, 205, 50, 140] if x > 0 else 
                     [128, 128, 128, 120]
        )
    
    # Environmental and cost metrics
    df['Collection_Cost'] = df['Total Kgs in Jul 2025'] * 5  # ₹5 per kg
    df['Processing_Cost'] = df['Total Kgs in Jul 2025'] * 2  # ₹2 per kg
    
    # Community classification
    def classify_community(row):
        if row['Total Households'] > 80:
            return "Large Residential"
        elif row['Total Households'] > 40:
            return "Medium Residential"
        elif row['Total Households'] > 20:
            return "Small Residential"
        else:
            return "Community Housing"
    
    df['Community_Type'] = df.apply(classify_community, axis=1)
    
    # Update map center based on data
    if len(df) > 0:
        st.session_state.map_center_lat = df['Latitude'].mean()
        st.session_state.map_center_lon = df['Longitude'].mean()
    
    return df

# ===== FILE UPLOAD HANDLER =====
def handle_file_upload():
    """Enhanced file upload with immediate processing"""
    st.markdown("### 📤 Upload Your Waste Management Data")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded successfully! {len(df)} records found.")
            
            # Show preview
            with st.expander("📊 Data Preview"):
                st.dataframe(df.head(), use_container_width=True)
                st.write(f"**Columns:** {list(df.columns)}")
            
            # Process data
            with st.spinner("🔄 Processing data and calculating metrics..."):
                processed_df = process_data(df)
                
                if processed_df is not None:
                    st.session_state.df = processed_df
                    st.session_state.filtered_df = processed_df  # Initialize filtered data
                    st.session_state.data_loaded = True
                    st.success("✅ Data processed successfully! All metrics calculated.")
                    
                    # Show quick stats
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Communities", len(processed_df))
                    with col2:
                        st.metric("Cities", processed_df['City'].nunique())
                    with col3:
                        st.metric("Total Waste", f"{processed_df['Total Kgs in Jul 2025'].sum():,.0f} kg")
                    with col4:
                        if 'Segregation Compliace%' in processed_df.columns:
                            st.metric("Avg Compliance", f"{processed_df['Segregation Compliace%'].mean():.1f}%")
                        else:
                            st.metric("Avg Tonnage", f"{processed_df.get('Tonnage', pd.Series([0])).mean():.1f}")
                    
                    return processed_df
                else:
                    st.error("❌ Failed to process data. Please check your file format.")
                    return None
        
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")
            return None
    
    return None

# ===== VISUALIZATION FUNCTIONS =====
def create_metrics_cards(df):
    """Create enhanced metrics cards with new metrics"""
    if df is None or len(df) == 0:
        return
    
    total_waste = df['Total Kgs in Jul 2025'].sum()
    total_communities = len(df)
    total_cost = df['Collection_Cost'].sum() + df['Processing_Cost'].sum()
    critical_count = len(df[df['Collection_Status'] == 'Critical'])
    
    # New metrics
    total_tonnage = df.get('Tonnage', pd.Series([0])).sum()
    total_co2_averted = df.get('CO2 Kgs Averted', pd.Series([0])).sum()
    avg_participation = df.get('Households Participation', pd.Series([0])).mean()
    avg_compliance = df.get('Segregation Compliace%', pd.Series([0])).mean()
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    metrics = [
        (f"{total_waste:,.0f}", "Total Waste (kg)", "🗑️"),
        (f"{total_tonnage:,.1f}", "Total Tonnage", "⚖️"),
        (f"{total_co2_averted:,.0f}", "CO2 Averted (kg)", "🌱"),
        (f"{avg_participation:.1f}%", "Avg Participation", "👥"),
        (f"{avg_compliance:.1f}%", "Avg Compliance", "✅")
    ]
    
    for i, (value, label, icon) in enumerate(metrics):
        with [col1, col2, col3, col4, col5][i]:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{icon} {value}</h3>
                <p>{label}</p>
            </div>
            """, unsafe_allow_html=True)

# ===== MAIN APPLICATION =====
def main():
    """Main application function"""
    # Initialize session state
    init_session_state()
    
    # Load custom CSS
    load_custom_css()
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1 style="color: white; text-align: center; margin: 0;">
            🏙️ Enhanced Smart Waste Management Dashboard with Advanced Search
        </h1>
        <p style="color: white; text-align: center; margin: 0; opacity: 0.8;">
            Interactive 3D Visualization • Real-time Monitoring • Smart Search & Filtering
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar - View mode selector
    view_mode = create_view_mode_selector()
    
    # Initialize with sample data if no data is loaded
    if not st.session_state.data_loaded:
        with st.spinner("🔄 Loading sample data..."):
            sample_df = create_real_sample_data()
            processed_df = process_data(sample_df)
            if processed_df is not None:
                st.session_state.df = processed_df
                st.session_state.filtered_df = processed_df
                st.session_state.data_loaded = True
                st.success("✅ Sample data loaded successfully!")
    
    # File upload section
    uploaded_df = handle_file_upload()
    if uploaded_df is not None:
        st.session_state.df = uploaded_df
        st.session_state.filtered_df = uploaded_df
    
    # Search interface
    if st.session_state.data_loaded:
        search_params = create_search_interface()
        
        # Perform search and filtering
        st.session_state.filtered_df = perform_search(st.session_state.df, search_params)
        
        # Display search results
        results_count = display_search_results(
            st.session_state.df, 
            st.session_state.filtered_df, 
            search_params
        )
        
        # Use filtered data for all visualizations
        display_df = st.session_state.filtered_df
        
        # Show metrics for filtered data
        if len(display_df) > 0:
            create_metrics_cards(display_df)
            
            if view_mode == 'maps':
                # Maps view with 3D visualization
                st.markdown("## 🗺️ Interactive 3D Waste Collection Map")
                
                # Map controls
                map_controls = create_map_controls()
                
                # Create 3D visualization
                if HAS_PYDECK and len(display_df) > 0:
                    # Calculate zoom-responsive dimensions
                    dimensions = calculate_zoom_responsive_dimensions(st.session_state.zoom_level)
                    
                    # Create layers
                    rectangular_layer = create_rectangular_bars_layer(
                        display_df, 
                        elevation_scale=dimensions['elevation_scale'],
                        bar_width_meters=dimensions['bar_width']
                    )
                    
                    if rectangular_layer:
                        layers = [rectangular_layer]
                        
                        # View state parameters
                        view_state = {
                            'longitude': st.session_state.map_center_lon,
                            'latitude': st.session_state.map_center_lat,
                            'zoom': st.session_state.zoom_level,
                            'pitch': st.session_state.pitch,
                            'bearing': st.session_state.bearing
                        }
                        
                        # Create and display the deck
                        deck = create_advanced_3d_deck(display_df, layers, view_state)
                        if deck:
                            st.pydeck_chart(deck, use_container_width=True)
                        else:
                            st.warning("⚠️ Unable to create 3D visualization")
                    else:
                        st.warning("⚠️ No data available for 3D visualization")
                else:
                    st.warning("⚠️ PyDeck not available for 3D visualization")
            
            else:
                # Website view with charts and tables
                st.markdown("## 📊 Comprehensive Analytics Dashboard")
                
                # City-wise analysis
                if len(display_df) > 0:
                    city_analysis = display_df.groupby('City').agg({
                        'Total Kgs in Jul 2025': 'sum',
                        'Total Households': 'sum',
                        'Community': 'count'
                    }).rename(columns={'Community': 'Communities'})
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("### 🏙️ City-wise Waste Collection")
                        fig = px.bar(
                            city_analysis.reset_index(),
                            x='City',
                            y='Total Kgs in Jul 2025',
                            title="Waste Collection by City"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        st.markdown("### 🏘️ Community Distribution")
                        fig = px.pie(
                            city_analysis.reset_index(),
                            values='Communities',
                            names='City',
                            title="Communities by City"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Status distribution
                    st.markdown("### 📊 Collection Status Analysis")
                    status_dist = display_df['Collection_Status'].value_counts()
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig = px.bar(
                            x=status_dist.index,
                            y=status_dist.values,
                            title="Communities by Collection Status",
                            color=status_dist.values,
                            color_continuous_scale="RdYlGn_r"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        # Scatter plot: Households vs Waste
                        fig = px.scatter(
                            display_df,
                            x='Total Households',
                            y='Total Kgs in Jul 2025',
                            color='Collection_Status',
                            size='Waste_Per_Household',
                            hover_data=['Community', 'City'],
                            title="Households vs Waste Generation"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed data table
                    st.markdown("### 📋 Detailed Community Data")
                    display_columns = ['City', 'Community', 'Pincode', 'Total Households', 
                                     'Total Kgs in Jul 2025', 'Collection_Status']
                    
                    if 'Segregation Compliace%' in display_df.columns:
                        display_columns.append('Segregation Compliace%')
                    
                    if 'Households Participation' in display_df.columns:
                        display_columns.append('Households Participation')
                    
                    st.dataframe(
                        display_df[display_columns],
                        use_container_width=True,
                        height=400
                    )
        else:
            st.warning("🔍 No data matches your search criteria. Please adjust your filters.")
    else:
        st.info("📤 Please upload your waste management data to begin analysis.")

if __name__ == "__main__":
    main()