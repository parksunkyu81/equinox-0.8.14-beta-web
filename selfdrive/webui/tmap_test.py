# tmap_test_fixed.py
import requests
import math
import sys

TMAP_APP_KEY = "51LQKkEf5a3JlI2fX423X5e661iUjISc2hy6LcRM"  # 본인 키
SEARCH_RADIUS = 300  # m (원하는 반경으로 변경)
API_RADIUS_PARAM = 1   # TMap API url에 넣을 radius (원 단위로 동작하는 경우가 있으니 필요시 조절)
ZOOM_LEVEL = 14

# 거리 계산 (m)
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1-a))

# 샘플링(세그먼트에서 일정 간격으로 포인트 생성)
def sample_line(lat1, lon1, lat2, lon2, interval_m=5):
    dist = haversine(lat1, lon1, lat2, lon2)
    n = max(1, int(dist / interval_m))
    points = [(lat1 + (lat2 - lat1) * i / n, lon1 + (lon2 - lon1) * i / n) for i in range(n+1)]
    return points

# coords에서 **세그먼트 리스트**(각 세그먼트는 [ [lon,lat], ... ]) 반환
def segments_from_coords(coords):
    """
    다양한 중첩 구조를 처리해서 세그먼트 리스트를 반환.
    예)
      [lon,lat] -> [[ [lon,lat] ]]
      [[lon,lat],[lon,lat]] -> [ [[lon,lat],[lon,lat]] ]
      [ [[[lon,lat],[lon,lat]], [[...]]] ] -> flattened segments
    """
    if not coords:
        return []
    # base: [lon, lat]
    if isinstance(coords[0], (int, float)):
        return [[coords]]
    # case: [ [lon,lat], [lon,lat] ] -> single segment
    if isinstance(coords[0], (list, tuple)) and isinstance(coords[0][0], (int, float)):
        return [list(coords)]
    # else nested: collect recursively
    segs = []
    for item in coords:
        segs.extend(segments_from_coords(item))
    return segs

# 간단한 bbox-필터 (deg 기준 근사)
def bbox_too_far(lat, lon, seg, radius_m):
    lons = [p[0] for p in seg if isinstance(p[0], (int,float))]
    lats = [p[1] for p in seg if isinstance(p[1], (int,float))]
    if not lons or not lats:
        return True
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)
    # margin in degrees
    deg_margin = radius_m / 111000.0
    if lat < (min_lat - deg_margin) or lat > (max_lat + deg_margin):
        return True
    if lon < (min_lon - deg_margin) or lon > (max_lon + deg_margin):
        return True
    return False

def query_tmap(lat, lon):
    url = f"https://apis.openapi.sk.com/tmap/traffic?version=1&centerLat={lat}&centerLon={lon}&trafficType=AUTO&radius={API_RADIUS_PARAM}&zoomLevel={ZOOM_LEVEL}"
    headers = {"appKey": TMAP_APP_KEY, "Accept": "application/json"}
    r = requests.get(url, headers=headers, timeout=8)
    r.raise_for_status()
    return r.json()

def find_nearest_road(lat, lon, features, search_radius_m=SEARCH_RADIUS):
    nearest = None
    min_dist = float("inf")
    considered = 0
    segs_checked = 0

    for f in features:
        geom = f.get("geometry", {}) or {}
        props = f.get("properties", {}) or {}
        coords = geom.get("coordinates", [])
        segments = segments_from_coords(coords)
        for seg in segments:
            segs_checked += 1
            # bbox 빠른 필터
            if bbox_too_far(lat, lon, seg, search_radius_m):
                continue
            considered += 1
            # 각 세그먼트의 선분별로 샘플링하여 가장 가까운 점 확인
            for i in range(len(seg)-1):
                lon1, lat1 = seg[i][0], seg[i][1]
                lon2, lat2 = seg[i+1][0], seg[i+1][1]
                for plat, plon in sample_line(lat1, lon1, lat2, lon2, interval_m=5):
                    d = haversine(lat, lon, plat, plon)
                    if d < min_dist and d <= search_radius_m:
                        min_dist = d
                        # store props + distance
                        nearest = {"props": props, "dist_m": d}
    return nearest, considered, segs_checked

if __name__ == "__main__":
    # 테스트 좌표들 (원하시면 여기다 여러개 넣어 돌려보세요)
    tests = [
        (37.5665, 126.9780),  # 서울 시청
        (37.5512, 126.9882),  # 명동 근처 예시
        (37.4915, 126.8760),

    ]

    for lat, lon in tests:
        print("== 테스트 좌표:", lat, lon)
        try:
            data = query_tmap(lat, lon)
            features = data.get("features", [])
            print("features 개수:", len(features))
            nearest, considered, segs_checked = find_nearest_road(lat, lon, features, SEARCH_RADIUS)
            print("segments checked:", segs_checked, "segments considered(after bbox):", considered)
            if nearest:
                props = nearest["props"]
                print("최단거리 (m):", round(nearest["dist_m"],1))
                print("속도:", props.get("speed"))
                print("혼잡도 코드:", props.get("congestion"), " / trafficIndex:", props.get("trafficIndex"))
                print("roadType:", props.get("roadType"))
            else:
                print("반경 내 도로 없음")
        except Exception as e:
            print("오류:", e)
        print()
