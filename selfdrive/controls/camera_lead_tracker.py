
# camera_lead_tracker.py
from collections import deque
from typing import Optional

class CameraLeadTracker:
    # Track strongest camera lead (modelV2.leads[*]) and produce smoothed distance/relative-velocity
    # plus a quick fast-GO decision for standstill/low-speed scenarios without radar.
    def __init__(
        self,
        prob_min: float = 0.20,
        vrel_th: float = 0.004,
        drel_rise_th: float = 0.05,
        rise_window_s: float = 0.25,
        present_ttl_s: float = 0.35,
        alpha_pos: float = 0.35,
        alpha_neg: float = 0.20,
        vkph_go_max: float = 15.0
    ):
        self.prob_min = float(prob_min)
        self.vrel_th = float(vrel_th)
        self.drel_rise_th = float(drel_rise_th)
        self.rise_window_s = float(rise_window_s)
        self.present_ttl_s = float(present_ttl_s)
        self.alpha_pos = float(alpha_pos)
        self.alpha_neg = float(alpha_neg)
        self.vkph_go_max = float(vkph_go_max)

        self._hist = deque(maxlen=64)  # (t, d_rel)
        self._last_valid_t = -1.0
        self._d_rel_s = None
        self._v_rel_s = None

    @staticmethod
    def _get_best_lead(modelV2):
        try:
            leads = getattr(modelV2, "leads", None)
            if not leads or len(leads) == 0:
                return None, None, None
            best = max(leads, key=lambda L: float(getattr(L, 'prob', 0.0) or 0.0))
            prob = float(getattr(best, "prob", 0.0) or 0.0)
            d_rel = getattr(best, "x", None)
            v_rel = getattr(best, "v", None)
            d_rel = float(d_rel) if d_rel is not None else None
            v_rel = float(v_rel) if v_rel is not None else None
            return prob, d_rel, v_rel
        except Exception:
            return None, None, None

    def _ewma(self, prev: Optional[float], value: Optional[float]) -> Optional[float]:
        if value is None:
            return prev
        if prev is None:
            return float(value)
        alpha = self.alpha_pos if value >= prev else self.alpha_neg
        return float(prev + alpha * (value - prev))

    def update(self, modelV2, v_kph: float, brake_pedal: bool, now_s: float):
        prob, d_rel, v_rel = self._get_best_lead(modelV2)

        present = False
        if prob is not None and prob >= self.prob_min:
            present = True
            self._last_valid_t = now_s
        elif self._last_valid_t >= 0.0 and (now_s - self._last_valid_t) <= self.present_ttl_s:
            present = True
        else:
            present = False

        if d_rel is not None:
            self._hist.append((now_s, float(d_rel)))
            self._d_rel_s = self._ewma(self._d_rel_s, d_rel)

            if v_rel is None and len(self._hist) >= 2:
                t0, x0 = self._hist[-2]
                t1, x1 = self._hist[-1]
                dt = max(1e-3, (t1 - t0))
                v_rel = (x1 - x0) / dt

        self._v_rel_s = self._ewma(self._v_rel_s, v_rel)

        drel_rise = None
        try:
            if len(self._hist) >= 2:
                t_now = now_s
                t_old = t_now - self.rise_window_s
                x_old = None
                x_now = self._hist[-1][1]
                for t, x in self._hist:
                    if t >= t_old:
                        x_old = x
                        break
                if x_old is not None:
                    drel_rise = float(x_now - x_old)
        except Exception:
            drel_rise = None

        go_now = False
        go_score = 0.0
        why = ""

        if (not brake_pedal) and (v_kph <= self.vkph_go_max) and present:
            f1 = 0.0
            if self._v_rel_s is not None:
                f1 = max(0.0, min(1.0, (self._v_rel_s - self.vrel_th) * 100.0))
            f2 = 0.0
            if drel_rise is not None:
                f2 = 1.0 if drel_rise >= self.drel_rise_th else max(0.0, drel_rise / max(1e-6, self.drel_rise_th))
            f3 = 0.0
            if prob is not None:
                f3 = max(0.0, min(1.0, (prob - self.prob_min) / max(1e-6, 1.0 - self.prob_min)))

            go_score = 0.45 * f1 + 0.40 * f2 + 0.15 * f3

            if (self._v_rel_s is not None and self._v_rel_s > self.vrel_th) or                (drel_rise is not None and drel_rise > self.drel_rise_th):
                go_now = True
                why = "v_rel_s/d_rel rise positive"
            elif go_score >= 0.65:
                go_now = True
                why = "score>=0.65"

        return {
            "present": bool(present),
            "prob": float(prob) if prob is not None else None,
            "d_rel": float(d_rel) if d_rel is not None else None,
            "v_rel": float(v_rel) if v_rel is not None else None,
            "d_rel_s": float(self._d_rel_s) if self._d_rel_s is not None else None,
            "v_rel_s": float(self._v_rel_s) if self._v_rel_s is not None else None,
            "drel_rise": float(drel_rise) if drel_rise is not None else None,
            "go_now": bool(go_now),
            "go_score": float(go_score),
            "why": why
        }
