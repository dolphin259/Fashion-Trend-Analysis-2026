from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np
from datetime import date
import os

app = Flask(__name__)

# --- CẤU HÌNH & LOAD MODEL ---
TET_2026 = date(2026, 2, 17)

# Lưu ý: Chạy lệnh python tại thư mục 'fashion_trend_app'
# Cấu trúc:
# fashion_trend_app/
#   ├── app.py
#   └── model/ (chứa file .pkl)
# ds_pre_merge/ (nằm ngang hàng fashion_trend_app, chứa csv)

try:
    # 1. Load Model & Encoder (Sửa đúng tên file có chữ _gop)
    model = joblib.load('model/final_model_tet_2026_gop.pkl')
    encoders = joblib.load('model/label_encoders_v2.pkl')
    print("--- ✅ Đã tải Model & Encoders thành công ---")

    # 2. Load Dữ liệu lịch sử (để lấy danh sách sản phẩm)
    # Dùng ../ để lùi ra khỏi fashion_trend_app, vào ds_pre_merge
    df_raw = pd.read_csv('../ds_pre_merge/ds_history.csv')
    df_raw.columns = [c.lower().strip() for c in df_raw.columns]
    
    # Tạo danh sách sản phẩm nền (Category + Style + Material)
    BASE_PRODUCTS = df_raw[['category', 'style', 'material']].drop_duplicates()
    
    # Chuẩn hóa text cho sản phẩm nền
    for col in BASE_PRODUCTS.columns:
        BASE_PRODUCTS[col] = BASE_PRODUCTS[col].astype(str).str.lower().str.strip()

except FileNotFoundError as e:
    print(f"❌ LỖI KHỞI TẠO: {e}")
    print("Vui lòng kiểm tra kỹ tên file trong thư mục 'model' và 'ds_pre_merge'")
    exit()

# --- HÀM LOGIC (GIỐNG PREDICT_V4) ---

def get_exact_weather_scenario(target_month, target_year, region_name):
    """Lấy thông tin thời tiết chính xác từ file CSV"""
    try:
        # Đọc file weather từ thư mục cha
        df_w = pd.read_csv('../ds_pre_merge/ds_weather.csv')

        # Mapping tên vùng
        mapping_to_csv = {
            'miền bắc': 'North', 'miền trung': 'Central', 'miền nam': 'South'
        }
        r_low = region_name.strip().lower()
        csv_region = mapping_to_csv.get(r_low, 'North') # Default North

        # Lọc dữ liệu
        mask = (df_w['Month'] == int(target_month)) & \
               (df_w['Year'] == int(target_year)) & \
               (df_w['Region'] == csv_region)

        row = df_w[mask]
        
        # Nếu không tìm thấy, thử tìm dòng đại diện (chỉ theo tháng/vùng)
        if row.empty:
            mask_backup = (df_w['Month'] == int(target_month)) & (df_w['Region'] == csv_region)
            row = df_w[mask_backup]

        if row.empty:
            return None # Không có dữ liệu thời tiết

        data = row.iloc[0]

        # Mapping thời tiết sang Tiếng Việt để khớp Encoder
        mapping_weather_vi = {
            'cold': 'lạnh',
            'cool': 'mát mẻ',
            'hot': 'nóng',
            'sunny': 'nhiều nắng',
            'rain': 'mưa'
        }
        raw_condition = str(data['Weather_Condition']).lower()
        vi_condition = mapping_weather_vi.get(raw_condition, raw_condition)

        return {
            'perceived_temp': data['Perceived_Temp'],
            'temp_max': data['Temp_Max'],
            'temp_min': data['Temp_Min'],
            'humidity': data['Humidity'],
            'weather_condition': vi_condition,
            'region_model': r_low
        }
    except Exception as e:
        print(f"Lỗi đọc weather: {e}")
        return None

def gop_ten_san_pham(row):
    cat, mat = str(row['category']), str(row['material'])
    if mat in ['nan', 'none', 'không xác định']:
        return cat
    return f"{cat} chất {mat}"

# --- ROUTE FLASK ---

@app.route('/', methods=['GET', 'POST'])
def home():
    best_product = None
    recommendations = []
    user_input = {}
    weather_info = None # Biến để gửi thông tin thời tiết ra giao diện

    if request.method == 'POST':
        try:
            # 1. Lấy Input
            r_input = request.form.get('region')
            m_input = int(request.form.get('month'))
            y_input = int(request.form.get('year'))

            user_input = {'region': r_input, 'month': m_input, 'year': y_input}

            # 2. Lấy thông tin thời tiết tự động
            w_stats = get_exact_weather_scenario(m_input, y_input, r_input)
            
            if w_stats:
                weather_info = w_stats # Lưu để hiển thị
                
                # 3. Tạo DataFrame dự báo (Test DF)
                test_df = BASE_PRODUCTS.copy()

                # Gán thông tin ngữ cảnh
                test_df['region'] = w_stats['region_model']
                test_df['weather_condition'] = w_stats['weather_condition']
                test_df['trend_year'] = y_input
                test_df['trend_month'] = m_input
                
                # Tính ngày đến Tết
                pred_date = date(y_input, m_input, 15)
                test_df['days_to_tet'] = (pred_date - TET_2026).days

                # Gán chỉ số thời tiết
                for k in ['perceived_temp', 'temp_max', 'temp_min', 'humidity']:
                    test_df[k] = w_stats[k]

                # Tạo cột product_type
                test_df['product_type'] = test_df.apply(gop_ten_san_pham, axis=1)

                # 4. Encoding & Predict
                encoded_df = test_df.copy()
                # Cẩn thận với nhãn lạ (dùng try/except hoặc để mặc định nếu cần)
                try:
                    for col in ['product_type', 'style', 'region', 'weather_condition']:
                        encoded_df[col] = encoders[col].transform(test_df[col])
                    
                    features = ['product_type', 'style', 'trend_month', 'region',
                                'perceived_temp', 'temp_max', 'temp_min', 'humidity',
                                'weather_condition', 'days_to_tet']
                    
                    test_df['predicted_score'] = model.predict(encoded_df[features])

                    # 5. Lấy Top kết quả
                    sorted_df = test_df.sort_values('predicted_score', ascending=False)
                    
                    def format_row(row):
                        return {
                            'category': row['category'].title(),
                            'material': row['material'].title(),
                            'style': row['style'].title(),
                            'score': round(row['predicted_score'], 2)
                        }
                    
                    top_list = [format_row(row) for _, row in sorted_df.head(6).iterrows()]
                    
                    if top_list:
                        best_product = top_list[0]
                        recommendations = top_list[1:]

                except Exception as e:
                    print(f"Lỗi Encoding/Predict: {e}")
                    user_input['error'] = "Dữ liệu thời tiết hoặc sản phẩm có chứa giá trị lạ chưa được học."

            else:
                user_input['error'] = "Không tìm thấy dữ liệu thời tiết cho khu vực/thời gian này."

        except Exception as e:
            print(f"System Error: {e}")

    return render_template('index.html', 
                           best_product=best_product, 
                           recommendations=recommendations, 
                           user_input=user_input,
                           weather_info=weather_info)

if __name__ == '__main__':
    app.run(debug=True, port=5001)