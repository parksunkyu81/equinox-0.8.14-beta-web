import requests
import math

# ---------- 거리계산 ----------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1-a))

# ---------- 테스트 좌표 ----------
lat, lon = 37.5665, 126.9780  # 서울 시청

# ---------- TMap API ----------
TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"
url = f"https://apis.openapi.sk.com/tmap/traffic?version=1&centerLat={lat}&centerLon={lon}&trafficType=AUTO&radius=500&zoomLevel=14"
headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}

res = requests.get(url, headers=headers, timeout=5)
data = res.json()

print("응답 키 목록:", data.keys())

features = data.get("features", [])
print(f"features 개수: {len(features)}")

# ---------- 도로 상태 계산 ----------
SEARCH_RADIUS = 300
nearest = None
min_dist = float("inf")

for f in features:
    coords = f.get("geometry", {}).get("coordinates", [])
    props = f.get("properties", {})
    for i in range(len(coords)-1):
        lon1, lat1 = coords[i][:2]
        lon2, lat2 = coords[i+1][:2]
        for plat, plon in [(lat1, lon1), (lat2, lon2)]:
            d = haversine(lat, lon, plat, plon)
            if d < min_dist and d <= SEARCH_RADIUS:
                min_dist = d
                nearest = props

if nearest:
    congestion_map = {0:"정보없음",1:"원활",2:"서행",3:"지체",4:"정체"}
    roadtype_map = {
        "001": "고속도로",
        "002": "도시고속도로",
        "004": "주요도로",
        "005": "터널",
        "006": "한강교량",
        "007": "한강주변도로",
        "013": "수도권 주요국도"
    }
    print("🚦 도로 상태 결과")
    print("속도:", nearest.get("speed"))
    print("혼잡도:", congestion_map.get(nearest.get("congestion"), "정보없음"))
    print("도로유형:", roadtype_map.get(str(nearest.get("roadType")), "알수없음"))
else:
    print("❌ 반경 내 도로 없음")
