import datetime
import joblib
import pandas as pd
import streamlit as st
from pipeline_utils import FeatureEngineer  # Dibutuhkan saat joblib memuat pipeline

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Maintenance & Estimasi Biaya Kendaraan",
    page_icon="🚗",
    layout="wide"
)


@st.cache_resource
def load_model(model_path="best_model.joblib"):
    return joblib.load(model_path)


def format_idr(amount: float) -> str:
    return f"Rp {int(round(amount, -3)):,}".replace(",", ".")


def estimate_repair_cost(
    need_maintenance: int,
    vehicle_model: str,
    engine_size: int,
    tire_condition: str,
    brake_condition: str,
    battery_status: str,
    reported_issues: int,
    accident_history: int,
    maintenance_history: str,
    warranty_expiry_date: datetime.date,
    insurance_premium: float,
):
    """Menghitung rincian estimasi biaya perawatan/perbaikan dalam Rupiah (IDR)."""
    model_multiplier = {
        "Motorcycle": 0.45,
        "Car": 1.0,
        "SUV": 1.25,
        "Van": 1.3,
        "Truck": 1.65,
        "Bus": 1.85,
    }.get(vehicle_model, 1.0)

    engine_factor = 1.0 + max(0, (engine_size - 1500) / 5000.0)
    multiplier = model_multiplier * engine_factor

    breakdown = []

    if need_maintenance == 1:
        breakdown.append({
            "Komponen / Item": "Servis Rutin & Tune-Up Dasar (Ganti Oli, Filter, Inspeksi)",
            "Min (IDR)": 500_000 * multiplier,
            "Max (IDR)": 1_200_000 * multiplier,
        })
    else:
        breakdown.append({
            "Komponen / Item": "Pengecekan Berkala Ringan (Opsional)",
            "Min (IDR)": 200_000 * multiplier,
            "Max (IDR)": 450_000 * multiplier,
        })

    if tire_condition == "Worn Out":
        breakdown.append({
            "Komponen / Item": "Penggantian Ban Aus + Spooring & Balancing",
            "Min (IDR)": 2_000_000 * multiplier,
            "Max (IDR)": 4_500_000 * multiplier,
        })

    if brake_condition == "Worn Out":
        breakdown.append({
            "Komponen / Item": "Penggantian Kampas & Pengecekan Sistem Rem",
            "Min (IDR)": 800_000 * multiplier,
            "Max (IDR)": 2_000_000 * multiplier,
        })

    if battery_status == "Weak":
        breakdown.append({
            "Komponen / Item": "Penggantian Aki (Battery) Lemah",
            "Min (IDR)": 900_000 * multiplier,
            "Max (IDR)": 2_200_000 * multiplier,
        })

    if reported_issues > 0:
        breakdown.append({
            "Komponen / Item": f"Diagnosa & Perbaikan Keluhan Tercatat ({reported_issues} keluhan)",
            "Min (IDR)": 350_000 * reported_issues * multiplier,
            "Max (IDR)": 750_000 * reported_issues * multiplier,
        })

    if accident_history > 0 and need_maintenance == 1:
        breakdown.append({
            "Komponen / Item": f"Inspeksi Rangka & Suspensi Pasca Riwayat Kecelakaan ({accident_history}x)",
            "Min (IDR)": 500_000 * multiplier,
            "Max (IDR)": 1_500_000 * multiplier,
        })

    if maintenance_history == "Poor" and need_maintenance == 1:
        breakdown.append({
            "Komponen / Item": "Penanganan Penumpukan Servis (Maintenance History: Poor)",
            "Min (IDR)": 400_000 * multiplier,
            "Max (IDR)": 1_000_000 * multiplier,
        })

    total_min = sum(item["Min (IDR)"] for item in breakdown)
    total_max = sum(item["Max (IDR)"] for item in breakdown)

    # Hitung potongan garansi & perlindungan asuransi
    discount_rate = 0.0
    notes = []

    is_under_warranty = warranty_expiry_date >= datetime.date.today()
    if is_under_warranty and need_maintenance == 1:
        discount_rate += 0.30
        notes.append("Garansi aktif (-30%)")

    if insurance_premium > 0 and need_maintenance == 1:
        if insurance_premium >= 20000:
            ins_disc = 0.25
        elif insurance_premium >= 10000:
            ins_disc = 0.15
        else:
            ins_disc = 0.10
        discount_rate += ins_disc
        notes.append(f"Perlindungan Asuransi (-{int(ins_disc * 100)}%)")

    # Batasi total potongan maksimal 60% agar tetap realistis (biaya risiko sendiri / deductible)
    discount_rate = min(discount_rate, 0.60)

    discount_note = None
    delta_label = "Tarif Standar Bengkel"
    if discount_rate > 0:
        total_min *= (1 - discount_rate)
        total_max *= (1 - discount_rate)
        delta_label = f"Total Potongan -{int(discount_rate * 100)}%"
        discount_note = (
            f"Potongan estimasi biaya **{int(discount_rate * 100)}%** telah diterapkan dari: "
            + " + ".join(notes)
            + "."
        )

    return breakdown, total_min, total_max, discount_note, delta_label


st.title("🚗 Prediksi Kebutuhan Maintenance & Estimasi Biaya")
st.write(
    "Aplikasi klasifikasi **Need_Maintenance** berbasis Machine Learning (**Decision Tree**) "
    "yang dilengkapi perhitungan **estimasi biaya perawatan/perbaikan** berdasarkan kondisi komponen, garansi, dan asuransi kendaraan."
)

try:
    model = load_model("best_model.joblib")
except FileNotFoundError:
    st.error(
        "File `best_model.joblib` tidak ditemukan. "
        "Pastikan file model sudah berada di folder yang sama dengan `app.py`."
    )
    st.stop()
except Exception as e:
    st.error(f"Gagal memuat `best_model.joblib`: {e}")
    st.stop()

st.divider()

with st.form("vehicle_form"):
    st.subheader("1. Identitas & Spesifikasi Kendaraan")
    col1, col2, col3 = st.columns(3)

    with col1:
        vehicle_model = st.selectbox(
            "Vehicle Model",
            ["Car", "SUV", "Truck", "Van", "Bus", "Motorcycle"],
            index=0
        )
        fuel_type = st.selectbox(
            "Fuel Type",
            ["Petrol", "Diesel", "Electric"],
            index=0
        )

    with col2:
        transmission_type = st.selectbox(
            "Transmission Type",
            ["Automatic", "Manual"],
            index=0
        )
        engine_size = st.number_input(
            "Engine Size (CC)",
            min_value=100,
            max_value=8000,
            value=1500,
            step=100
        )

    with col3:
        vehicle_age = st.number_input(
            "Vehicle Age (Tahun)",
            min_value=0,
            max_value=40,
            value=4,
            step=1
        )
        owner_type = st.selectbox(
            "Owner Type",
            ["First", "Second", "Third"],
            index=0
        )

    st.subheader("2. Riwayat Pemakaian, Servis & Administrasi")
    col4, col5, col6 = st.columns(3)

    with col4:
        mileage = st.number_input(
            "Mileage (km)",
            min_value=0,
            max_value=1000000,
            value=55000,
            step=1000
        )
        odometer_reading = st.number_input(
            "Odometer Reading (km)",
            min_value=0,
            max_value=1000000,
            value=55200,
            step=1000
        )
        fuel_efficiency = st.number_input(
            "Fuel Efficiency (km/l)",
            min_value=1.0,
            max_value=50.0,
            value=14.5,
            step=0.5
        )

    with col5:
        maintenance_history = st.selectbox(
            "Maintenance History",
            ["Good", "Average", "Poor"],
            index=0
        )
        service_history = st.number_input(
            "Service History (Jumlah Servis)",
            min_value=0,
            max_value=100,
            value=5,
            step=1
        )
        reported_issues = st.number_input(
            "Reported Issues (Keluhan Tercatat)",
            min_value=0,
            max_value=50,
            value=1,
            step=1
        )

    with col6:
        accident_history = st.number_input(
            "Accident History (Jumlah Kecelakaan)",
            min_value=0,
            max_value=20,
            value=0,
            step=1
        )
        insurance_premium = st.number_input(
            "Insurance Premium",
            min_value=0.0,
            max_value=100000.0,
            value=18000.0,
            step=500.0
        )
        last_service_date = st.date_input(
            "Last Service Date",
            value=datetime.date(2024, 6, 15)
        )
        warranty_expiry_date = st.date_input(
            "Warranty Expiry Date",
            value=datetime.date(2025, 6, 15)
        )

    st.subheader("3. Kondisi Komponen Utama")
    col7, col8, col9 = st.columns(3)

    with col7:
        tire_condition = st.selectbox(
            "Tire Condition",
            ["New", "Good", "Worn Out"],
            index=1
        )

    with col8:
        brake_condition = st.selectbox(
            "Brake Condition",
            ["New", "Good", "Worn Out"],
            index=1
        )

    with col9:
        battery_status = st.selectbox(
            "Battery Status",
            ["New", "Good", "Weak"],
            index=1
        )

    submitted = st.form_submit_button(
        "Prediksi Maintenance & Hitung Estimasi Biaya",
        type="primary",
        use_container_width=True
    )

if submitted:
    input_df = pd.DataFrame([{
        "Vehicle_Model": vehicle_model,
        "Mileage": mileage,
        "Maintenance_History": maintenance_history,
        "Reported_Issues": reported_issues,
        "Vehicle_Age": vehicle_age,
        "Fuel_Type": fuel_type,
        "Transmission_Type": transmission_type,
        "Engine_Size": engine_size,
        "Odometer_Reading": odometer_reading,
        "Last_Service_Date": str(last_service_date),
        "Warranty_Expiry_Date": str(warranty_expiry_date),
        "Owner_Type": owner_type,
        "Insurance_Premium": insurance_premium,
        "Service_History": service_history,
        "Accident_History": accident_history,
        "Fuel_Efficiency": fuel_efficiency,
        "Tire_Condition": tire_condition,
        "Brake_Condition": brake_condition,
        "Battery_Status": battery_status,
    }])

    try:
        prediction = int(model.predict(input_df)[0])
        proba = model.predict_proba(input_df)[0] if hasattr(model, "predict_proba") else None

        breakdown, total_min, total_max, discount_note, delta_label = estimate_repair_cost(
            need_maintenance=prediction,
            vehicle_model=vehicle_model,
            engine_size=engine_size,
            tire_condition=tire_condition,
            brake_condition=brake_condition,
            battery_status=battery_status,
            reported_issues=reported_issues,
            accident_history=accident_history,
            maintenance_history=maintenance_history,
            warranty_expiry_date=warranty_expiry_date,
            insurance_premium=insurance_premium,
        )

        st.divider()
        res_col1, res_col2 = st.columns([1.2, 1])

        with res_col1:
            if prediction == 1:
                st.error("⚠️ **Hasil Prediksi: PERLU MAINTENANCE (Need_Maintenance = 1)**")
                if proba is not None:
                    st.write(f"Probabilitas Perlu Maintenance: **{proba[1] * 100:.2f}%**")
                st.write(
                    "Rekomendasi: Segera jadwalkan pemeriksaan dan perbaikan komponen yang terdeteksi aus/lemah."
                )
            else:
                st.success("✅ **Hasil Prediksi: TIDAK PERLU MAINTENANCE (Need_Maintenance = 0)**")
                if proba is not None:
                    st.write(f"Probabilitas Kondisi Normal: **{proba[0] * 100:.2f}%**")
                st.write(
                    "Kendaraan berada dalam kondisi normal berdasarkan parameter dan riwayat servis saat ini."
                )

        with res_col2:
            st.metric(
                label="💰 Estimasi Total Biaya Perawatan / Perbaikan",
                value=f"{format_idr(total_min)} – {format_idr(total_max)}",
                delta=delta_label,
                delta_color="normal" if discount_note else "off",
            )

        if discount_note:
            st.info(discount_note)

       st.subheader("📋 Rincian Estimasi Biaya Per Komponen")
       table_md = "| Komponen / Item Pekerjaan | Estimasi Minimum | Estimasi Maksimum |\n"
       table_md += "| :--- | :--- | :--- |\n"
       for item in breakdown:
           table_md += (
               f"| {item['Komponen / Item']} "
               f"| {format_idr(item['Min (IDR)'])} "
               f"| {format_idr(item['Max (IDR)'])} |\n"
           )
         st.markdown(table_md)

        st.caption(
            "*Catatan: Prediksi status maintenance dihasilkan oleh model Decision Tree, sedangkan "
            "estimasi biaya dihitung secara rule-based berdasarkan spesifikasi kendaraan, kondisi komponen, garansi, dan perlindungan asuransi.*"
        )
    except Exception as e:
        st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")
