import streamlit as st
import pandas as pd
import numpy as np
import joblib

@st.cache_resource
def load_model():
    return joblib.load("energy_model.pkl")

model = load_model()

scaler = joblib.load('scaler.pkl')
feature_columns = joblib.load("feature_columns.pkl")

st.title("🌍 Energy Consumption Prediction")
st.write("Enter the features below to predict Energy Consumption:")

Year = st.number_input("Year", min_value=1980, max_value=2019, value=2000)
GDP = st.number_input("GDP (Billion USD)", min_value=0.0, value=100.0)

Population = st.number_input(
    "Population (in thousands, e.g. 220000 = 220M)",
    min_value=0.0,
    value=1000.0
)

Energy_production = st.number_input(
    "Energy Production (Quadrillion BTU)",
    min_value=0.0,
    value=1.0
)

Energy_intensity_per_capita = st.number_input(
    "Energy Intensity per Capita (Million BTU per person)",
    min_value=0.0,
    value=1.0
)

Energy_intensity_by_GDP = st.number_input(
    "Energy Intensity by GDP (BTU per USD)",
    min_value=0.0,
    value=1.0
)

CO2_emission = st.number_input(
    "CO₂ Emissions (Million metric tons)",
    min_value=0.0,
    value=1.0
)

raw_text = """
World Afghanistan Albania Algeria American Samoa Angola Antarctica
Antigua and Barbuda Argentina Armenia Aruba Australia Austria Azerbaijan
Bahrain Bangladesh Barbados Belarus Belgium Belize Benin Bermuda Bhutan
Bolivia Bosnia and Herzegovina Botswana Brazil British Virgin Islands
Brunei Bulgaria Burkina Faso Burma Burundi Cabo Verde Cambodia Cameroon
Canada Cayman Islands Central African Republic Chad Chile China Colombia
Comoros Congo-Brazzaville Congo-Kinshasa Cook Islands Costa Rica Croatia
Cuba Cyprus Czech Republic Côte d’Ivoire Denmark Djibouti Dominica
Dominican Republic Ecuador Egypt El Salvador Equatorial Guinea Eritrea
Estonia Eswatini Ethiopia Falkland Islands Faroe Islands Fiji Finland
France Gabon Gambia, The Georgia Germany Ghana Greece Greenland Grenada
Guatemala Guinea Guyana Haiti Honduras Hong Kong Hungary Iceland India
Indonesia Iran Iraq Ireland Israel Italy Jamaica Japan Jordan Kazakhstan
Kenya Kosovo Kuwait Kyrgyzstan Laos Latvia Lebanon Liberia Libya Lithuania
Luxembourg Malaysia Maldives Mali Malta Mexico Mongolia Montenegro Morocco
Mozambique Namibia Nepal Netherlands New Zealand Nicaragua Niger Nigeria
North Korea Norway Oman Pakistan Panama Peru Philippines Poland Portugal
Qatar Romania Russia Rwanda Saudi Arabia Senegal Serbia Singapore Slovakia
Slovenia Somalia South Africa South Korea Spain Sri Lanka Sudan Sweden
Switzerland Syria Taiwan Tajikistan Tanzania Thailand Tunisia Turkey
Turkmenistan Uganda Ukraine United Arab Emirates United Kingdom
United States Uruguay Uzbekistan Venezuela Vietnam Yemen Zambia Zimbabwe
"""
countries = raw_text.split("\n")
countries = " ".join(countries).split("  ")
countries = [c.strip() for c in countries if c.strip()]

country_list = countries

energy_type_list = ['coal','natural_gas','petroleum_n_other_liquids','nuclear','renewables_n']


input_dict = {
    'Year': [Year],
    'GDP': [GDP],
    'Population': [Population],
    'Energy_production': [Energy_production],
    'Energy_intensity_per_capita': [Energy_intensity_per_capita],
    'Energy_intensity_by_GDP': [Energy_intensity_by_GDP],
    'CO2_emission': [CO2_emission]
}

# Country list directly from trained features
country_list = sorted(
    [c.replace("Country_", "") for c in feature_columns if c.startswith("Country_")]
)

energy_type_list = ['coal','natural_gas','petroleum_n_other_liquids','nuclear','renewables_n']

Country = st.selectbox("Country", country_list)
Energy_type = st.selectbox("Energy Type", energy_type_list)


input_df = pd.DataFrame(input_dict)

input_df = input_df.reindex(columns=feature_columns, fill_value=0)

input_scaled = scaler.transform(input_df)

prediction = model.predict(input_scaled)
st.success(f"Predicted Energy Consumption: {prediction[0]:.2f}")
