import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium

import laskenta as lk

BASE_URL = "https://raw.githubusercontent.com/TTEVAR/MaFYproj/refs/heads/main/"
ACC_URL = BASE_URL + "Linear_Acceleration.csv"
GPS_URL = BASE_URL + "Location.csv"

st.set_page_config(page_title="Päivän liikunta", layout="centered")

@st.cache_data
def lataa(url):
    return lk.lue_data(url)

acc = lataa(ACC_URL)
gps = lataa(GPS_URL)

t_acc = acc[lk.etsi_sarake(acc, "time")].to_numpy()
a_y = acc[lk.etsi_sarake(acc, "acceleration", "y")].to_numpy()
t_gps = gps[lk.etsi_sarake(gps, "time")].to_numpy()
lat = gps[lk.etsi_sarake(gps, "latitude")].to_numpy()
lon = gps[lk.etsi_sarake(gps, "longitude")].to_numpy()
nopeus = gps[lk.etsi_sarake(gps, "velocity")].to_numpy()

dt = np.mean(np.diff(t_acc))
fs = 1.0 / dt
kesto = t_acc[-1] - t_acc[0]

a_y_suod = lk.suodata(a_y, fs)
askelia_suodatus = lk.askeleet_suodatuksella(a_y_suod)

taajuudet, teho = lk.tehospektri(a_y, dt)
f_askel, askelia_fourier = lk.askeleet_fourierilla(a_y, dt)

matka_m = lk.kokonaismatka(lat, lon)
keskinopeus = float(np.nanmean(nopeus))
if askelia_suodatus > 0:
    askelpituus_cm = matka_m / askelia_suodatus * 100
else:
    askelpituus_cm = 0.0


st.title("Päivän liikunta")
st.write("Askelmäärä laskettuna suodatuksen avulla:", f"`{askelia_suodatus:.1f}`", "askelta")
st.write("Askelmäärä laskettuna Fourier-analyysin avulla:", f"`{askelia_fourier:.1f}`", "askelta")
st.write("Keskinopeus:", f"`{keskinopeus:.1f}`", "m/s")
st.write("Kokonaismatka:", f"`{matka_m / 1000:.2f}`", "km")
st.write(f"Askelpituus on {askelpituus_cm:.0f} cm")

st.header("Suodatettu kiihtyvyysdatan y-komponentti")
df_suod = pd.DataFrame({"Suodatettu a_y (m/s^2)": a_y_suod}, index=t_acc - t_acc[0])
st.line_chart(df_suod, x_label="Aika [s]", y_label="Suodatettu a_y (m/s^2)")

st.header("Tehospektri")
df_spektri = pd.DataFrame({"Teho": teho}, index=taajuudet)
st.line_chart(df_spektri, x_label="Taajuus [Hz]", y_label="Teho")
st.caption(f"Voimakkain huippu: {f_askel:.2f} Hz (askeltaajuus)")

st.header("Karttakuva")
kartta = folium.Map(location=[float(np.mean(lat)), float(np.mean(lon))], zoom_start=15)
folium.PolyLine(list(zip(lat, lon)), color="blue", weight=4).add_to(kartta)
kartta.fit_bounds([[float(lat.min()), float(lon.min())], [float(lat.max()), float(lon.max())]])
st_folium(kartta, width=700, height=650, returned_objects=[])
