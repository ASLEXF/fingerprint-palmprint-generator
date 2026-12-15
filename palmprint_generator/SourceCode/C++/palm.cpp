#include "palm.h"

#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

constexpr int kFingers = 5;
constexpr int kPalm = 7;
constexpr int kAngles = 32;
// Period bins over period_min_..period_max_ (0.85-2.8x the base): 0.075x the base each, as fine
// as the 8 bins over 0.85-1.5x were before the finger segments went to 2.5x.
constexpr int kPeriods = 26;
constexpr int kIterations = 10;
constexpr double kRidgePeriodCm = 0.048;
constexpr double kMinPeriodPx = 5.0;
// Ridge growth: every pass rescales the filtered field to this RMS before the tanh. With the
// kernels normalised to a unit answer on their own ridge spacing the whole hand settles at one
// level, about 0.78 RMS: rounded ridges of even thickness on pads, phalanges and palm alike.
constexpr double kRidgeDrive = 1.4;

// Slow variation of the palm's relief in 0.5 cm cells (height map only): the ridge amplitude
// by +-kPalmSwell of itself, the ground level by +-kPalmLift relief units. These were 0.3 and
// 0.12, half a ridge's own height, and rendered as camouflage blotches across the palm.
constexpr double kPalmSwell = 0.08;
constexpr double kPalmLift = 0.015;

// The ridge period eases from one region's value to the next over this Gaussian sigma (cm), so
// the 2.5x phalanges meet the fingertips and the palm in a gradient, not a step.
constexpr double kPeriodBlend = 0.12;
// Extra period variation on the middle and proximal phalanges, in cells of this size (cm):
// parallel ridges have to split and end where their spacing changes.
constexpr double kSegmentPeriodCell = 0.7;
constexpr double kSegmentPeriodNoise = 0.08;

// Ridge flow relaxation (relax_orientation). The designed flow is put together from separate
// fields: one per phalanx, five blended ones on the palm. Where two of them meet at a steep
// angle the ridges of one used to stop dead against the other's along a line. On a coarse grid
// the flow is smoothed in doubled-angle space, pass after pass, while being pulled back to the
// design wherever the design agrees with itself; along such a line it does not, so there the
// flow is free to turn from one side's direction to the other's.
constexpr double kRelaxCell = 0.04;      // cm per cell of the working grid
constexpr double kRelaxStep = 0.08;      // Gaussian sigma of one smoothing pass, cm
constexpr int kRelaxPasses = 40;
constexpr double kRelaxLength = 0.10;    // cm over which the kept design may still be smoothed
constexpr double kRelaxBorder = 0.30;    // cm either side of a line where two fields meet
constexpr double kRelaxWindow = 0.12;    // cm: window in which the design's coherence is measured there
constexpr double kRelaxFree = 0.75;      // coherence at and below which the design is let go
constexpr double kRelaxHeld = 0.95;      // coherence from which it is kept in full
constexpr double kBlendFree = 0.40;      // the same for the palm's blend: |weighted mean of the
constexpr double kBlendHeld = 0.75;      // fields' doubled-angle vectors| (two at 60 deg: 0.5)
constexpr double kGuidePull = 1.0;       // pull of a full-strength guide line, per pass
constexpr double kGuideAgree = 0.6;      // cos(2 x angle to the line) from which the pull is full
// Palm landmarks are written in a design frame and pass through anat() into the model
// frame. anat() widens the hand 1.15x and lengthens the palm below the knuckles 1.31x, so
// the standard hand is about 18 cm long with an 11 cm palm and an 8 cm breadth (ANSUR II
// medians: hand 18.0/19.3 cm, breadth 7.8/8.8 cm for women/men). Fingers are built in the
// model frame directly.
constexpr double kAnatCenterX = 6.2;
constexpr double kAnatWiden = 1.15;
constexpr double kAnatKnuckles = 10.5;
constexpr double kAnatStretch = 1.31;

cv::Point2d anat(const cv::Point2d& p) {
    return {kAnatCenterX + kAnatWiden * (p.x - kAnatCenterX),
        p.y <= kAnatKnuckles ? p.y : kAnatKnuckles + kAnatStretch * (p.y - kAnatKnuckles)};
}

cv::Point2d anat(double x, double y) { return anat(cv::Point2d(x, y)); }

// Palm outline in the design frame, radial wrist corner first, clockwise over the knuckles.
const cv::Point2d kPalmOutline[] = {
    {3.35, 18.7}, {2.35, 16.6}, {1.55, 14.0}, {2.45, 11.5}, {3.55, 9.35}, {4.70, 8.95},
    {6.20, 8.70}, {7.70, 8.95}, {9.20, 9.35}, {10.15, 9.85}, {10.75, 12.6}, {10.45, 15.6},
    {9.45, 18.7}, {6.40, 19.00}
};

// Shape of the outline softening, in cm of the model frame (art values).
constexpr double kWebZoneDepth = 1.0;    // webs between fingers reach at most this far from the bases
constexpr double kWebClose = 0.30;       // gaps narrower than twice this are filled inside that zone
constexpr double kThumbWebClose = 0.55;  // rounding of the thumb-index web
constexpr double kThumbBaseClose = 0.70; // rounding where the thumb's outer edge meets the thenar
constexpr double kEdgeSmooth = 0.10;     // Gaussian sigma for the final corner rounding

// The thenar's arcs are circles around a point this far up the thumb's axis from its base (cm).
// At 1.1 cm (the first version) the arcs beside the thumb base ran along the thumb, up to 80
// degrees off the thumb's own cross ridges; from here they meet them within about 30.
constexpr double kThenarArcCentre = 2.8;

// Interdigital loop core and its triradius, cm below the gap between two finger bases.
constexpr double kLoopCoreDepth = 0.8;
constexpr double kLoopDeltaDepth = 1.4;

// Standard-hand measurements in the model frame with every shape factor at 1 (wrist crease
// to middle fingertip, and breadth at the metacarpal heads).
// Fingers were drawn 7.2 cm (middle) and looked too short; this lengthens all five by a
// user-requested 12%, a preference rather than a literature value. kStandardHand grows with
// it so the population's hand length stays the target and the palm shrinks accordingly.
constexpr double kFingerLengthScale = 1.12;
constexpr double kStandardHand = 19.06;
constexpr double kStandardBreadth = 8.1;

// Centre of the hand-shape warp in the model frame (middle of the palm). The taper acts
// from the knuckles (model y about 9) to the bottom of the palm (about 21.2); fingers and
// wrist take the value at its ends.
const cv::Point2d kShapeCenter(6.2, 14.7);
constexpr double kTaperFrom = -5.7;
constexpr double kTaperTo = 6.6;

cv::Point2d dir_of(double angle) {
    return {std::cos(angle), std::sin(angle)};
}

cv::Point2d rot90(const cv::Point2d& d) {
    return {-d.y, d.x};
}

double norm2d(const cv::Point2d& d) {
    return std::sqrt(d.x * d.x + d.y * d.y);
}

cv::Point2d unit(const cv::Point2d& d) {
    double n = norm2d(d);
    if (n < 1e-8) return {1, 0};
    return {d.x / n, d.y / n};
}

double smoothstep(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Crease depth profile, tuned in the crease editor and exported from it:
// depth = kCreaseDepth * cross(u) * along(t), in relief units (1 unit = -relief mm). u is the
// distance from the centre line over the local crease radius (0..kCrossReach), t the position
// along the whole stroke (0..1).
constexpr double kCreaseDepth = 1.6;
constexpr double kCrossReach = 2.5;
const double kCrossPoints[][2] = {{0, 0.93}, {0.529, 0.767}, {0.978, 0.562}, {1.687, 0.288}, {2.5, 0.095}};
const double kAlongPoints[][2] = {{0, 0}, {0.497, 0.6}, {1, 0}};
constexpr int kProfileLut = 1024;

// Monotone cubic (Fritsch-Carlson) through the points, sampled at kProfileLut steps over 0..x_end.
template <size_t N>
std::vector<float> profile_lut(const double (&pts)[N][2], double x_end) {
    double h[N - 1], d[N - 1], m[N];
    for (size_t i = 0; i + 1 < N; ++i) {
        h[i] = pts[i + 1][0] - pts[i][0];
        d[i] = (pts[i + 1][1] - pts[i][1]) / h[i];
    }
    auto edge = [](double h0, double h1, double d0, double d1) {
        double v = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        if (v * d0 <= 0) return 0.0;
        if (d0 * d1 <= 0 && std::abs(v) > 3 * std::abs(d0)) return 3 * d0;
        return v;
    };
    for (size_t i = 1; i + 1 < N; ++i) {
        if (d[i - 1] * d[i] <= 0) {
            m[i] = 0;
        } else {
            const double w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1];
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
        }
    }
    m[0] = edge(h[0], h[1], d[0], d[1]);
    m[N - 1] = edge(h[N - 2], h[N - 3], d[N - 2], d[N - 3]);
    std::vector<float> lut(kProfileLut);
    for (int i = 0; i < kProfileLut; ++i) {
        const double x = double(i) / (kProfileLut - 1) * x_end;
        double y;
        if (x <= pts[0][0]) {
            y = pts[0][1];
        } else if (x >= pts[N - 1][0]) {
            y = pts[N - 1][1];
        } else {
            size_t k = 0;
            while (k + 2 < N && x > pts[k + 1][0]) ++k;
            const double t = (x - pts[k][0]) / h[k], t2 = t * t, t3 = t2 * t;
            y = (2 * t3 - 3 * t2 + 1) * pts[k][1] + (t3 - 2 * t2 + t) * h[k] * m[k]
                + (-2 * t3 + 3 * t2) * pts[k + 1][1] + (t3 - t2) * h[k] * m[k + 1];
        }
        lut[i] = static_cast<float>(std::clamp(y, 0.0, 1.0));
    }
    return lut;
}

// splitmix64 finalizer. cv::RNG streams from nearby seeds start out correlated.
uint64_t mix_seed(uint64_t x) {
    x = (x + 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 31)) * 0x94D049BB133111EBull;
    return x ^ (x >> 29);
}

const char* pattern_name(int pattern) {
    switch (pattern) {
    case 1: return "arch";
    case 2: return "tented";
    case 3: return "whorl";
    case 4: return "left-loop";
    case 5: return "right-loop";
    case 6: return "twin-loop";
    default: return "?";
    }
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

PalmPrint::PalmPrint(int dpi, unsigned seed, bool right_hand, const Population& population)
    : dpi_(dpi), pop_(&population), seed_(seed), right_hand_(right_hand) {
    rng_ = cv::RNG(stream_seed(2));
    scale_ = dpi_ / 2.54;
    margin_ = std::max(8, static_cast<int>(std::lround(px(0.45))));
}

// Each random stream gets its own salt: lines 0, pads 1, rng_ 2, shape 3, palm patterns 4.
// The population name is folded in too, so one seed gives unrelated hands under different
// presets instead of the same draws against different thresholds.
uint64_t PalmPrint::stream_seed(int stream) const {
    uint64_t name_hash = 1469598103934665603ull;  // FNV-1a
    for (const char* c = pop_->name; *c; ++c) name_hash = (name_hash ^ static_cast<unsigned char>(*c)) * 1099511628211ull;
    return mix_seed(static_cast<uint64_t>(seed_) + (static_cast<uint64_t>(stream) << 32) + name_hash);
}

cv::Point2d PalmPrint::warp(const cv::Point2d& p) const {
    const double dy = p.y - kShapeCenter.y;
    const double taper = 1.0 + shape_taper_ * std::clamp(dy, kTaperFrom, kTaperTo);
    return {kShapeCenter.x + shape_scale_ * shape_ax_ * taper * (p.x - kShapeCenter.x),
        kShapeCenter.y + shape_scale_ * shape_ay_ * dy};
}

cv::Point2d PalmPrint::unwarp(const cv::Point2d& q) const {
    const double dy = (q.y - kShapeCenter.y) / (shape_scale_ * shape_ay_);
    const double taper = 1.0 + shape_taper_ * std::clamp(dy, kTaperFrom, kTaperTo);
    return {kShapeCenter.x + (q.x - kShapeCenter.x) / (shape_scale_ * shape_ax_ * taper),
        kShapeCenter.y + dy};
}

// Ridge direction theta at canonical point p, carried through the warp's Jacobian.
double PalmPrint::warp_angle(const cv::Point2d& p, double theta) const {
    const double dy = p.y - kShapeCenter.y;
    const double taper = 1.0 + shape_taper_ * std::clamp(dy, kTaperFrom, kTaperTo);
    const double slope = dy > kTaperFrom && dy < kTaperTo ? shape_taper_ : 0.0;
    const double c = std::cos(theta), s = std::sin(theta);
    const double vx = shape_ax_ * (taper * c + slope * (p.x - kShapeCenter.x) * s);
    const double vy = shape_ay_ * s;
    return std::atan2(vy, vx);
}

cv::Point PalmPrint::to_px(const cv::Point2d& p) const {
    const cv::Point2d q = warp(p);
    return {
        cvRound((q.x - bounds_.x) * scale_ + margin_),
        cvRound((q.y - bounds_.y) * scale_ + margin_)
    };
}

cv::Point2d PalmPrint::to_cm(int x, int y) const {
    return unwarp({bounds_.x + (x - margin_) / scale_, bounds_.y + (y - margin_) / scale_});
}

void PalmPrint::fill_ellipse(cv::Mat& mask, const cv::Point2d& center, double a, double b, double angle_deg) const {
    // Centre and axes are in the design frame; every point goes through anat() and the warp.
    const double t = angle_deg * CV_PI / 180.0;
    const cv::Point2d u(std::cos(t), std::sin(t)), v(-std::sin(t), std::cos(t));
    std::vector<cv::Point> poly;
    for (int k = 0; k < 180; ++k) {
        double phi = 2 * CV_PI * k / 180;
        poly.push_back(to_px(anat(center + u * (a * std::cos(phi)) + v * (b * std::sin(phi)))));
    }
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{poly}, cv::Scalar(255), cv::LINE_8);
}

// Closed Catmull-Rom curve through kPalmOutline, so the corners of the control polygon come
// out rounded. Design frame, cm.
static std::vector<cv::Point2d> palm_outline_curve() {
    const int n = static_cast<int>(sizeof(kPalmOutline) / sizeof(kPalmOutline[0]));
    std::vector<cv::Point2d> pts;
    for (int i = 0; i < n; ++i) {
        const cv::Point2d& p0 = kPalmOutline[(i + n - 1) % n];
        const cv::Point2d& p1 = kPalmOutline[i];
        const cv::Point2d& p2 = kPalmOutline[(i + 1) % n];
        const cv::Point2d& p3 = kPalmOutline[(i + 2) % n];
        const int samples = std::max(2, cvCeil(norm2d(p2 - p1) / 0.05));
        for (int k = 0; k < samples; ++k) {
            const double t = static_cast<double>(k) / samples, t2 = t * t, t3 = t2 * t;
            pts.push_back((p1 * 2.0 + (p2 - p0) * t + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2
                + (p1 * 3.0 - p0 - p2 * 3.0 + p3) * t3) * 0.5);
        }
    }
    return pts;
}

std::vector<cv::Point> PalmPrint::palm_outline_px() const {
    std::vector<cv::Point> poly;
    for (const auto& p : palm_outline_curve()) poly.push_back(to_px(anat(p)));
    return poly;
}

double PalmPrint::singularity(const cv::Point2d& p, const cv::Point2d* cores, int n_core,
    const cv::Point2d* deltas, int n_delta, int pattern) {
    double theta = 0;
    if (n_core > 0) {
        for (int i = 0; i < n_core; ++i)
            theta += std::atan2(cores[i].y - p.y, cores[i].x - p.x) / n_core;
    }
    if (n_delta > 0) {
        double sum = 0;
        for (int i = 0; i < n_delta; ++i)
            sum += std::atan2(deltas[i].y - p.y, deltas[i].x - p.x);
        theta -= sum / n_delta;
        theta *= n_delta / 2.0;
    }
    if (pattern == TENTED_ARCH) theta -= CV_PI;
    return theta;
}

double PalmPrint::sherlock(const cv::Point2d& p, const cv::Point2d* cores, int n_core,
    const cv::Point2d* deltas, int n_delta, double base) {
    double theta = base;
    for (int i = 0; i < n_core; ++i)
        theta += 0.5 * std::atan2(p.y - cores[i].y, p.x - cores[i].x);
    for (int i = 0; i < n_delta; ++i)
        theta -= 0.5 * std::atan2(p.y - deltas[i].y, p.x - deltas[i].x);
    return theta;
}

std::vector<cv::Point2d> PalmPrint::bezier(const cv::Point2d& a, const cv::Point2d& b, const cv::Point2d& c, int n) {
    std::vector<cv::Point2d> pts;
    pts.reserve(n);
    for (int i = 0; i < n; ++i) {
        double t = n == 1 ? 0 : static_cast<double>(i) / (n - 1);
        double u = 1.0 - t;
        pts.push_back(a * (u * u) + b * (2 * u * t) + c * (t * t));
    }
    return pts;
}

// Uniform Catmull-Rom through every control point, sampled about every `step` cm.
std::vector<cv::Point2d> PalmPrint::catmull_rom(const std::vector<cv::Point2d>& ctrl, double step) {
    std::vector<cv::Point2d> pts;
    const int n = static_cast<int>(ctrl.size());
    if (n < 2) return ctrl;
    for (int i = 0; i + 1 < n; ++i) {
        const cv::Point2d& p0 = ctrl[std::max(0, i - 1)];
        const cv::Point2d& p1 = ctrl[i];
        const cv::Point2d& p2 = ctrl[i + 1];
        const cv::Point2d& p3 = ctrl[std::min(n - 1, i + 2)];
        int samples = std::max(2, cvCeil(norm2d(p2 - p1) / step));
        for (int k = 0; k < samples; ++k) {
            double t = static_cast<double>(k) / samples;
            double t2 = t * t, t3 = t2 * t;
            pts.push_back((p1 * 2.0 + (p2 - p0) * t + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2
                + (p1 * 3.0 - p0 - p2 * 3.0 + p3) * t3) * 0.5);
        }
    }
    pts.push_back(ctrl.back());
    return pts;
}

void PalmPrint::build_geometry() {
    const char* names[kFingers] = {"thumb", "index", "middle", "ring", "little"};
    // Model frame. Middle finger 7.2 cm * kFingerLengthScale from its base; finger breadths
    // 1.4-2.4 cm.
    const cv::Point2d bases[kFingers] = {
        anat(3.15, 12.55), anat(4.55, 9.15), anat(6.20, 8.82), anat(7.75, 9.05), anat(9.15, 9.48)
    };
    const double axes[kFingers] = {-2.12, -1.74, -1.60, -1.46, -1.30};
    const double lengths[kFingers] = {6.3, 6.5, 7.2, 6.65, 5.4};
    const double widths[kFingers] = {2.35, 1.8, 1.93, 1.75, 1.4};
    const int segments[kFingers] = {2, 3, 3, 3, 3};

    // Digital triradii a-d sit about 0.8 cm below the base of each finger, on its axis.
    // The axial triradius t is placed so that atd is about 40 degrees (adults about 41,
    // SD 6-10).
    for (int i = 0; i < 4; ++i) tri_[i] = bases[i + 1] + cv::Point2d(0, 0.8);
    tri_[4] = {6.75, 17.6};

    // Hand shape from its own stream: changing it leaves patterns and creases as they were.
    cv::RNG shape(stream_seed(3));
    // Sex, then hand length and breadth from the population's female/male figures. The
    // standard hand (all factors 1) is kStandardHand long and kStandardBreadth wide.
    sex_ = shape.uniform(0, 2);
    const double hand_cm = pop_->hand_mean[sex_] + pop_->hand_sd[sex_] * std::clamp(shape.gaussian(1.0), -2.5, 2.5);
    shape_scale_ = hand_cm / kStandardHand;
    const double breadth_ratio = (pop_->breadth_mean[sex_] / pop_->hand_mean[sex_]) / (kStandardBreadth / kStandardHand);
    shape_ax_ = breadth_ratio * shape.uniform(0.95, 1.05);
    shape_ay_ = shape.uniform(0.96, 1.04);
    shape_taper_ = shape.uniform(-0.025, 0.025);
    shape_ax_ *= palm_fit_width_;
    shape_ay_ *= palm_fit_length_;
    length_scale_ = shape_scale_ * std::sqrt(shape_ax_ * shape_ay_);
    const double spread = shape.uniform(0.75, 1.3);
    // Mostly abduction: turning the thumb towards the palm lays its edge over the life line.
    const double thumb_turn = shape.uniform(-0.15, 0.02);
    double finger_len[kFingers];
    for (int i = 0; i < kFingers; ++i) finger_len[i] = shape.uniform(0.95, 1.05);

    // Ridge period and pore spacing follow sex (women have finer ridges and denser pores).
    base_period_ = std::max(kMinPeriodPx, px(kRidgePeriodCm * pop_->ridge_scale[sex_] * ridge_user_scale_));
    period_min_ = base_period_ * 0.85;
    period_max_ = base_period_ * 2.8;   // bin range kept from the 2.5x phalanges; the used periods top out near 1.3x
    pore_spacing_cm_ = pop_->pore_cell[sex_];
    {
        char buf[160];
        std::snprintf(buf, sizeof(buf), " sex=%s size=%.2f width=%.2f length=%.2f taper=%+.3f spread=%.2f thumb=%+.2f",
            sex_ ? "M" : "F", shape_scale_, shape_ax_, shape_ay_, shape_taper_, spread, thumb_turn);
        shape_summary_ = buf;
    }

    for (int i = 0; i < kFingers; ++i) {
        Finger& f = fingers_[i];
        f.name = names[i];
        f.base = bases[i];
        f.axis = axes[i] + rng_.uniform(-0.04, 0.04);
        // Fingers fan out around the middle finger's axis; the thumb swings about its base.
        f.axis = i == 0 ? f.axis + thumb_turn : axes[2] + (f.axis - axes[2]) * spread;
        f.length = lengths[i] * kFingerLengthScale * rng_.uniform(0.96, 1.04) * finger_len[i];
        f.width = widths[i] * rng_.uniform(0.96, 1.04);
        f.segments = segments[i];
        if (f.segments == 2) {
            f.frac[0] = 0.56;
            f.frac[1] = 0.44;
            f.frac[2] = 0;
        } else {
            f.frac[0] = 0.42;
            f.frac[1] = 0.32;
            f.frac[2] = 0.26;
        }
        const FingerFit& fit = finger_fit_[i];
        f.length *= fit.scale;
        if (fit.has_frac)
            for (int s = 0; s < 3; ++s) f.frac[s] = s < f.segments ? fit.frac[s] : 0.0;
        f.slope = rng_.uniform(-0.3, 0.3);
        f.prox_bow = rng_.uniform(0.2, 0.5) * (rng_.uniform(0, 2) ? 1.0 : -1.0);
        f.pip_lines = 1 + rng_.uniform(0, 3);
        f.axis_dir = dir_of(f.axis);
        f.across = rot90(f.axis_dir);
        f.radial = i == 0 ? unit({-0.82, -0.25}) : f.across * -1.0;

        // One draw per finger against the population's per-finger table. In the left-hand
        // model LEFT_LOOP opens towards the little finger (ulnar), RIGHT_LOOP towards the thumb.
        {
            const int order[6] = {LEFT_LOOP, RIGHT_LOOP, WHORL, TWIN_LOOP, ARCH, TENTED_ARCH};
            const double* w = pop_->finger[i];
            double total = 0;
            for (int k = 0; k < 6; ++k) total += w[k];
            double roll = rng_.uniform(0.0, total);
            f.pattern = order[0];
            for (int k = 0; k < 6; ++k) {
                if (roll < w[k]) {
                    f.pattern = order[k];
                    break;
                }
                roll -= w[k];
            }
        }

        double acc = 0;
        f.seg_at[0] = 0;
        for (int s = 0; s < f.segments; ++s) {
            acc += f.length * f.frac[s];
            f.seg_at[s + 1] = acc;
        }

        double distal_from = f.seg_at[f.segments - 1];
        double distal_len = f.length - distal_from;
        cv::Point2d distal_base = f.base + f.axis_dir * distal_from;
        cv::Point2d core = distal_base + f.axis_dir * (distal_len * 0.55);
        cv::Point2d base_dir = f.axis_dir * -1.0;
        f.n_core = 0;
        f.n_delta = 0;
        if (f.pattern == WHORL || f.pattern == TWIN_LOOP) {
            // Twin-loop cores sit apart and staggered along the axis; closer they read as a bullseye.
            cv::Point2d offset = f.pattern == TWIN_LOOP
                ? f.across * (f.width * 0.17) + f.axis_dir * (distal_len * 0.10) : cv::Point2d(0, 0);
            f.cores[0] = core + offset;
            f.cores[1] = core - offset;
            f.n_core = f.pattern == TWIN_LOOP ? 2 : 1;
            f.deltas[0] = core + f.across * (f.width * 0.30) + base_dir * (distal_len * 0.18);
            f.deltas[1] = core - f.across * (f.width * 0.30) + base_dir * (distal_len * 0.18);
            f.n_delta = 2;
        } else if (f.pattern == LEFT_LOOP || f.pattern == RIGHT_LOOP) {
            f.cores[0] = core;
            f.n_core = 1;
            double side = f.pattern == LEFT_LOOP ? 1.0 : -1.0;
            f.deltas[0] = core + f.radial * (side * f.width * 0.34) + base_dir * (distal_len * 0.22);
            f.n_delta = 1;
        }
    }

    // Pad shaping draws from its own stream so the rest of the hand keeps its noise.
    cv::RNG tips(stream_seed(1));
    for (auto& f : fingers_) {
        f.tip_arch = tips.uniform(0.55, 0.8);
        f.twist = f.pattern == WHORL ? tips.uniform(0.2, 0.45) * (tips.uniform(0, 2) ? 1.0 : -1.0) : 0.0;
        for (int k = 0; k < 3; ++k) {
            double wavelength = tips.uniform(0.6, 1.2);
            double dir = tips.uniform(0.0, CV_PI);
            f.waves[k] = {std::cos(dir) * 2 * CV_PI / wavelength, std::sin(dir) * 2 * CV_PI / wavelength,
                tips.uniform(0.02, 0.035)};
            f.wave_phase[k] = tips.uniform(0.0, 2 * CV_PI);
        }
    }
    // Slow bends for the middle and proximal phalanges (wavelength 1.4-2.6 cm, up to about
    // 8 degrees each): at 2.5x the fingertip spacing a phalanx holds only some twenty ridges,
    // and straight parallel ones read as ruled lines. Own stream, so nothing else shifts.
    cv::RNG bends(stream_seed(6));
    for (auto& f : fingers_) {
        for (int k = 0; k < 2; ++k) {
            const double wavelength = bends.uniform(1.4, 2.6);
            const double dir = bends.uniform(0.0, CV_PI);
            f.bends[k] = {std::cos(dir) * 2 * CV_PI / wavelength, std::sin(dir) * 2 * CV_PI / wavelength,
                bends.uniform(0.07, 0.14)};
            f.bend_phase[k] = bends.uniform(0.0, 2 * CV_PI);
        }
    }

    thenar_whorl_ = rng_.uniform(0.0, 100.0) < pop_->thenar;
    thenar_core_ = anat(3.25 + rng_.uniform(-0.2, 0.2), 14.15 + rng_.uniform(-0.3, 0.3));
    hypo_pattern_ = rng_.uniform(0.0, 100.0) < pop_->hypothenar ? LEFT_LOOP : ARCH;
    central_angle_ = rng_.uniform(0.30, 0.52);

    // Interdigital patterns from their own stream.
    cv::RNG palm(stream_seed(4));
    inter_loop_[0] = palm.uniform(0.0, 100.0) < pop_->i2;
    inter_loop_[1] = palm.uniform(0.0, 100.0) < pop_->i3;
    inter_loop_[2] = palm.uniform(0.0, 100.0) < pop_->i4;

    auto consider = [&](const cv::Point2d& p) {
        bounds_.x = std::min(bounds_.x, p.x);
        bounds_.y = std::min(bounds_.y, p.y);
        bounds_.width = std::max(bounds_.width, p.x);
        bounds_.height = std::max(bounds_.height, p.y);
    };
    bounds_ = cv::Rect2d(1e9, 1e9, -1e9, -1e9);
    for (const auto& p : palm_outline_curve()) consider(warp(anat(p)));
    for (const auto& f : fingers_) {
        consider(warp(f.base));
        consider(warp(f.base + f.axis_dir * f.length));
        consider(warp(f.base + f.across * f.width));
        consider(warp(f.base - f.across * f.width));
        consider(warp(f.base + f.axis_dir * f.length + f.across * f.width));
        consider(warp(f.base + f.axis_dir * f.length - f.across * f.width));
    }
    {
        // Landmarks after both warps: wrist crease to middle fingertip, middle finger base to
        // wrist crease, breadth at the metacarpal heads (design y 10.2) and the atd angle.
        auto edge_x = [&](const cv::Point2d& a, const cv::Point2d& b, double y) {
            return anat(a + (b - a) * ((y - a.y) / (b.y - a.y)));
        };
        const Finger& mid = fingers_[2];
        const cv::Point2d wrist = warp(anat(6.4, 17.6));
        const cv::Point2d tip = warp(mid.base + mid.axis_dir * mid.length);
        const cv::Point2d radial = warp(edge_x({2.45, 11.5}, {3.55, 9.35}, 10.2));
        const cv::Point2d ulnar = warp(edge_x({10.15, 9.85}, {10.75, 12.6}, 10.2));
        const cv::Point2d ta = warp(tri_[0]) - warp(tri_[4]), td = warp(tri_[3]) - warp(tri_[4]);
        const double atd = std::acos(ta.dot(td) / (norm2d(ta) * norm2d(td))) * 180.0 / CV_PI;
        char buf[160];
        std::snprintf(buf, sizeof(buf), " hand=%.1f palm=%.1f breadth=%.1f middle=%.1f atd=%.0f",
            norm2d(tip - wrist), norm2d(warp(mid.base) - wrist), norm2d(ulnar - radial),
            mid.length * length_scale_, atd);
        shape_summary_ += buf;
    }
    double min_x = bounds_.x - 0.7;
    double min_y = bounds_.y - 0.7;
    double max_x = bounds_.width + 0.7;
    double max_y = bounds_.height + 0.7;
    bounds_ = cv::Rect2d(min_x, min_y, max_x - min_x, max_y - min_y);
}

void PalmPrint::add_segment(int finger, int region, const cv::Point2d& a, const cv::Point2d& b,
    double width_a, double width_b, bool cap) {
    cv::Point2d u = unit(b - a);
    cv::Point2d n(-u.y, u.x);
    cv::Point2d ha = n * (width_a * 0.5);
    cv::Point2d hb = n * (width_b * 0.5);
    cv::Point poly[4] = {to_px(a + ha), to_px(a - ha), to_px(b - hb), to_px(b + hb)};
    const int label = pack(region, finger);
    cv::fillConvexPoly(labels_, poly, 4, cv::Scalar(label), cv::LINE_8);
    if (cap) {
        int radius = std::max(1, cvRound(px_len(width_b * 0.5)));
        cv::circle(labels_, to_px(b), radius, cv::Scalar(label), cv::FILLED, cv::LINE_8);
    }
}

void PalmPrint::add_tapered(const cv::Point2d& a, const cv::Point2d& b, const cv::Point2d& c,
    double width_start, double width_mid, double width_end) {
    auto curve = bezier(a, b, c, 42);
    Stroke stroke;
    const double phase = rng_.uniform(0.0, 6.0);
    int max_radius = 1;
    stroke.pts.reserve(curve.size());
    stroke.radii.reserve(curve.size());
    for (int i = 0; i < static_cast<int>(curve.size()); ++i) {
        double t = curve.size() == 1 ? 0.0 : static_cast<double>(i) / (curve.size() - 1);
        double u = 1.0 - t;
        double width = u * u * width_start + 2 * u * t * width_mid + t * t * width_end;
        width *= (1.0 + 0.22 * std::sin(t * 16.0 + phase)) * crease_user_scale_;
        int radius = std::max(1, cvRound(px_len(width) * 0.5));
        max_radius = std::max(max_radius, radius);
        stroke.pts.push_back(to_px(curve[i]));
        stroke.radii.push_back(radius);
    }
    stroke.ragged = std::max(2, max_radius / 2);
    strokes_.push_back(std::move(stroke));
}

void PalmPrint::add_curve(const std::vector<cv::Point2d>& ctrl, double width_start, double width_mid,
    double width_end, cv::RNG& rng) {
    // One sample per pixel so the stamped circles always overlap.
    auto curve = catmull_rom(ctrl, 1.0 / (scale_ * length_scale_ * 1.15));
    std::vector<double> arc(curve.size(), 0.0);
    for (size_t i = 1; i < curve.size(); ++i) arc[i] = arc[i - 1] + norm2d(curve[i] - curve[i - 1]);
    const double total = std::max(1e-6, arc.back());
    const double phase = rng.uniform(0.0, 6.0);
    Stroke stroke;
    int max_radius = 1;
    stroke.pts.reserve(curve.size());
    stroke.radii.reserve(curve.size());
    for (size_t i = 0; i < curve.size(); ++i) {
        double t = arc[i] / total;
        double u = 1.0 - t;
        double width = u * u * width_start + 2 * u * t * width_mid + t * t * width_end;
        width *= (1.0 + 0.22 * std::sin(arc[i] * 2.7 + phase)) * crease_user_scale_;
        int radius = std::max(1, cvRound(px_len(width) * 0.5));
        max_radius = std::max(max_radius, radius);
        stroke.pts.push_back(to_px(curve[i]));
        stroke.radii.push_back(radius);
    }
    stroke.ragged = std::max(2, max_radius / 2);
    strokes_.push_back(std::move(stroke));
}

// Flexion creases of the palm, picked from a few anatomical layouts. Coordinates are the
// left-hand model in cm; start points sit just outside the outline and get clipped.
void PalmPrint::add_principal_lines(cv::RNG& rng) {
    auto jitter = [&](const cv::Point2d& p, double amount) {
        return p + cv::Point2d(rng.uniform(-amount, amount), rng.uniform(-amount, amount));
    };
    auto pick = [&](std::initializer_list<int> weights) {
        int total = 0;
        for (int w : weights) total += w;
        int roll = rng.uniform(0, total);
        int index = 0;
        for (int w : weights) {
            if (roll < w) return index;
            roll -= w;
            ++index;
        }
        return index - 1;
    };
    // A short side branch leaving the curve at `from` towards `dir`.
    auto fork = [&](const cv::Point2d& from, const cv::Point2d& dir, double length, double width) {
        cv::Point2d d = unit(dir);
        cv::Point2d side = rot90(d) * rng.uniform(-0.12, 0.12);
        add_curve({from, from + d * (length * 0.5) + side, from + d * length + side * 2.0},
            width, width * 0.8, width * 0.25, rng);
    };

    // Radial border between the index base and the thumb web, pushed 0.25 cm outward. The
    // web is where the thumb's ulnar edge meets the palm's radial edge.
    const Finger& thumb = fingers_[0];
    const Finger& index = fingers_[1];
    const cv::Point2d radial_top = index.base - index.across * (index.width * 0.5);
    const cv::Point2d radial_web = thumb_web();
    cv::Point2d radial_out = unit(rot90(radial_web - radial_top));
    if (radial_out.dot(radial_top - anat(6.2, 13.5)) < 0) radial_out = radial_out * -1.0;
    auto label_at = [&](const cv::Point2d& p) {
        cv::Point q = to_px(p);
        if (q.x < 0 || q.y < 0 || q.x >= labels_.cols || q.y >= labels_.rows) return 0;
        return static_cast<int>(labels_.at<uint8_t>(q));
    };
    // The outline is a curve now and the thumb web is rounded, so the radial edge can lie
    // beyond the chord; push out until the point, and the jitter around it, is clear of the
    // hand and the stroke still enters from outside.
    auto radial_at = [&](double t) {
        const cv::Point2d from = radial_top + (radial_web - radial_top) * t;
        double depth = 0.25;
        while (depth < 1.5 && label_at(from + radial_out * (depth - 0.12)) != 0) depth += 0.05;
        return from + radial_out * depth;
    };

    const bool simian = rng.uniform(0.0, 100.0) < pop_->simian;
    const bool separate = !simian && rng.uniform(0.0, 100.0) < pop_->separate;
    // The jitter is drawn once so the random sequence does not depend on the search below.
    const double life_t = separate ? 0.68 : 0.45;
    const cv::Point2d life_jitter = jitter(cv::Point2d(0, 0), 0.05);
    cv::Point2d life_start = radial_at(life_t) + life_jitter;
    {
        // The start has to be outside the hand and the stroke's second point (0.5, 0.8 further
        // on) on the palm. Next to the rounded thumb web either can fail; slide the start
        // along the radial edge towards the index base.
        auto on_finger = [&](const cv::Point2d& p) {
            const int l = label_at(p);
            return l != 0 && finger_of(l) != kPalm;
        };
        auto blocked = [&](const cv::Point2d& s) {
            return label_at(s) != 0 || on_finger(s + cv::Point2d(0.5, 0.8)) || on_finger(s + cv::Point2d(0.58, 0.88)) ||
                on_finger(s + cv::Point2d(0.42, 0.72));
        };
        for (double t = life_t - 0.05; t > 0.05 && blocked(life_start); t -= 0.05) life_start = radial_at(t) + life_jitter;
    }
    std::string summary;
    auto check_start = [&](const cv::Point2d& start, const cv::Point2d& next, const char* name) {
        const int a = label_at(start), b = label_at(next);
        if (a != 0 || (b != 0 && finger_of(b) != kPalm))
            std::cout << "warning: " << name << " starts on the hand or runs onto a finger (labels " << a << ", " << b << ")" << std::endl;
    };

    // Life line (thenar crease): arcs around the thenar eminence, widest about a third of
    // the way across the palm, and ends at the wrist, back towards the thumb, or short.
    {
        const double span = rng.uniform(0.0, 1.0);
        const double xw = 4.65 + 0.6 * span;
        std::vector<cv::Point2d> pts = {
            life_start,
            jitter(life_start + cv::Point2d(0.5, 0.8), 0.05),
            jitter(anat(4.25 + 0.3 * span, 11.6), 0.08),
            jitter(anat(xw - 0.1, 12.9), 0.08),
            jitter(anat(xw, 14.3), 0.08),
            jitter(anat(xw - 0.15, 15.6), 0.08)
        };
        const int end = pick({55, 25, 20});
        if (end == 0) {
            pts.push_back(jitter(anat(xw - 0.35, 16.8), 0.08));
            pts.push_back(jitter(anat(xw - 0.55, 17.6), 0.08));
        } else if (end == 1) {
            pts.push_back(jitter(anat(xw - 0.5, 16.6), 0.08));
            pts.push_back(jitter(anat(3.9, 17.2), 0.1));
        } else {
            pts.push_back(jitter(anat(xw - 0.3, 16.0), 0.08));
        }
        check_start(pts[0], pts[1], "life line");
        add_curve(pts, 0.08, 0.2, end == 2 ? 0.03 : 0.06, rng);
        if (rng.uniform(0, 100) < 25)
            fork(pts[5], cv::Point2d(0.6, 1.0), rng.uniform(0.8, 1.4), 0.05);
        summary += std::string(" life=") + (end == 0 ? "wrist" : end == 1 ? "thumb-base" : "short")
            + (span > 0.5 ? "/wide" : "/narrow");
    }

    if (simian) {
        // Single transverse crease replacing heart and head lines.
        add_curve({life_start, jitter(anat(4.4, 10.8), 0.08), jitter(anat(6.3, 11.25), 0.1),
            jitter(anat(8.5, 11.5), 0.1), jitter(anat(10.95, 11.6), 0.08)}, 0.08, 0.17, 0.08, rng);
        summary += " simian";
    } else {
        // Head line (proximal transverse crease): shares its first centimetre with the life
        // line, or starts on its own above it.
        const double tilt = rng.uniform(-0.25, 0.25);
        std::vector<cv::Point2d> head;
        if (separate) {
            // Not higher than about a third of the way down: above that the start can land on
            // the index base when the fingers are spread.
            const cv::Point2d s = jitter(radial_at(0.35), 0.04);
            head = {s, jitter(s + cv::Point2d(0.7, 0.7), 0.05), jitter(anat(5.0, 10.75), 0.06)};
        } else {
            head = {life_start, jitter(life_start + cv::Point2d(0.5, 0.8), 0.03), jitter(anat(4.8, 11.05), 0.06)};
        }
        head.push_back(jitter(anat(6.2, 11.65 + tilt * 0.5), 0.08));
        // Straight and drooping head lines split what the Sydney line leaves.
        const int sydney_w = cvRound(pop_->sydney * 10);
        const int head_end = pick({(1000 - sydney_w) * 53 / 100, (1000 - sydney_w) * 47 / 100, sydney_w});
        if (head_end == 0) {
            head.push_back(jitter(anat(7.4, 12.1 + tilt), 0.08));
            head.push_back(jitter(anat(8.4, 12.45 + tilt), 0.12));
        } else if (head_end == 1) {
            head.push_back(jitter(anat(7.2, 12.35 + tilt * 0.7), 0.08));
            head.push_back(jitter(anat(8.0, 13.2 + tilt * 0.5), 0.1));
            head.push_back(jitter(anat(8.6, 14.1), 0.15));
        } else {
            head.push_back(jitter(anat(7.6, 12.2 + tilt), 0.08));
            head.push_back(jitter(anat(9.3, 12.7 + tilt), 0.08));
            head.push_back(jitter(anat(11.0, 13.0 + tilt), 0.08));
        }
        check_start(head[0], head[1], "head line");
        add_curve(head, 0.07, 0.15, head_end == 2 ? 0.07 : 0.04, rng);
        if (head_end != 2 && rng.uniform(0, 100) < 25)
            fork(head[head.size() - 2], cv::Point2d(1.0, head_end == 1 ? -0.3 : 0.6), rng.uniform(0.6, 1.0), 0.04);

        // Heart line (distal transverse crease): from the ulnar border towards the index.
        // A separate head line passes close under the index, so the heart line stops short.
        const double yh = rng.uniform(11.0, 11.5);
        std::vector<cv::Point2d> heart = {
            anat(10.65, yh), jitter(anat(9.6, yh - 0.25), 0.06), jitter(anat(8.3, yh - 0.55), 0.08)
        };
        const int heart_end = separate ? (pick({40, 20}) == 0 ? 0 : 3) : pick({40, 25, 15, 20});
        if (heart_end == 0) {
            heart.push_back(jitter(anat(6.3, yh - 0.9), 0.08));
            heart.push_back(jitter(anat(5.6, yh - 1.15), 0.06));
            heart.push_back(jitter(anat(5.3, 9.8), 0.05));
        } else if (heart_end == 1) {
            heart.push_back(jitter(anat(6.3, yh - 0.85), 0.08));
            heart.push_back(jitter(anat(5.2, 10.15), 0.06));
            heart.push_back(jitter(anat(4.5, 9.85), 0.05));
        } else if (heart_end == 2) {
            heart.push_back(jitter(anat(6.0, yh - 0.7), 0.08));
            heart.push_back(jitter(anat(4.8, 10.4), 0.06));
            heart.push_back(jitter(anat(4.4, 10.25), 0.04));
        } else {
            heart.push_back(jitter(anat(7.0, yh - 0.75), 0.08));
            heart.push_back(jitter(anat(6.3, 10.05), 0.05));
        }
        add_curve(heart, 0.05, 0.13, 0.04, rng);
        if (rng.uniform(0, 100) < 35) {
            const cv::Point2d& tip = heart[heart.size() - 2];
            fork(tip, cv::Point2d(-0.6, rng.uniform(0, 2) ? 0.5 : -0.4), rng.uniform(0.5, 0.9), 0.04);
        }
        const char* heart_names[] = {"index-middle", "index", "radial", "middle"};
        const char* head_names[] = {"straight", "droop", "sydney"};
        summary = std::string(" heart=") + heart_names[heart_end] + " head=" + head_names[head_end]
            + (separate ? "/separate" : "/joined") + summary;
    }

    // Fate line: thin, often broken, from the wrist towards the middle finger.
    if (rng.uniform(0, 100) < 40) {
        const double x = rng.uniform(6.0, 6.5);
        const double top = simian ? 11.5 : rng.uniform(10.6, 12.0);
        if (rng.uniform(0, 2)) {
            add_curve({anat(x, 17.25), jitter(anat(x - 0.05, 15.5), 0.08), jitter(anat(x - 0.2, 13.8), 0.08),
                jitter(anat(x - 0.4, top), 0.06)}, 0.03, 0.06, 0.02, rng);
        } else {
            add_curve({anat(x, 17.25), jitter(anat(x - 0.05, 16.0), 0.06), jitter(anat(x - 0.1, 14.9), 0.06)}, 0.03, 0.05, 0.02, rng);
            add_curve({jitter(anat(x - 0.15, 14.4), 0.05), jitter(anat(x - 0.25, 13.2), 0.06), jitter(anat(x - 0.4, top), 0.06)},
                0.02, 0.05, 0.02, rng);
        }
        summary += " fate";
    }
    // Sun line under the ring finger.
    if (rng.uniform(0, 100) < 15) {
        add_curve({jitter(anat(8.1, 12.3), 0.1), jitter(anat(8.05, 11.6), 0.06), jitter(anat(7.95, 10.9), 0.06)}, 0.02, 0.04, 0.02, rng);
        summary += " sun";
    }
    line_summary_ = summary;
}

void PalmPrint::add_joint_crease(const Finger& finger, double along, double width_cm, double bulge_cm,
    double reach_across) {
    cv::Point2d mid = finger.base + finger.axis_dir * along;
    cv::Point2d a = mid - finger.across * (finger.width * 0.70);
    cv::Point2d c = mid + finger.across * (finger.width * reach_across);
    cv::Point2d bow = (a + c) * 0.5 + finger.axis_dir * bulge_cm;
    add_tapered(a, bow, c, width_cm * 0.75, width_cm, width_cm * 0.7);
}

// Where the thumb's ulnar edge meets the palm's radial edge (model frame, cm).
cv::Point2d PalmPrint::thumb_web() const {
    const Finger& thumb = fingers_[0];
    cv::Point2d web = anat(3.02, 10.39);
    const cv::Point2d e0 = anat(2.45, 11.5), e1 = anat(3.55, 9.35);
    const cv::Point2d q = thumb.base + thumb.across * (thumb.width * 0.5);
    const cv::Point2d d = thumb.axis_dir, e = e1 - e0;
    const double den = d.x * e.y - d.y * e.x;
    if (std::abs(den) > 1e-9) {
        const double r = (d.x * (q.y - e0.y) - d.y * (q.x - e0.x)) / den;
        if (r >= 0 && r <= 1) web = e0 + e * r;
    }
    return web;
}

// Natural hand outline from the stacked shapes: webs between the fingers, rounded valleys at
// the thumb, then a light blur-and-threshold that takes the corners and steps off the edge.
// Labels are only ever copied from neighbours (never blended), so they stay valid.
void PalmPrint::soften_outline() {
    cv::Mat mask;
    cv::compare(labels_, 0, mask, cv::CMP_GT);

    // Close gaps narrower than 2 * radius, but only inside `zone`. The pixels this adds belong
    // to the palm (never to a finger), so they get `label`.
    auto close_in = [&](const cv::Mat& zone, double radius_cm, int label) {
        const cv::Rect box = cv::boundingRect(zone) & cv::Rect(0, 0, mask.cols, mask.rows);
        if (box.empty()) return;
        const int r = std::max(2, cvRound(px_len(radius_cm)));
        const cv::Rect roi = cv::Rect(box.x - r - 2, box.y - r - 2, box.width + 2 * r + 4, box.height + 2 * r + 4)
            & cv::Rect(0, 0, mask.cols, mask.rows);
        cv::Mat closed;
        cv::morphologyEx(mask(roi), closed, cv::MORPH_CLOSE,
            cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * r + 1, 2 * r + 1)));
        cv::bitwise_and(closed, zone(roi), closed);
        cv::Mat fresh = closed & ~mask(roi);
        labels_(roi).setTo(label, fresh);
        cv::bitwise_or(mask(roi), closed, mask(roi));
    };

    // Webs: strip between the bases of each pair of neighbouring fingers, kWebZoneDepth deep.
    cv::Mat web_zone = cv::Mat::zeros(labels_.size(), CV_8U);
    for (int i = 1; i + 1 < kFingers; ++i) {
        const Finger& a = fingers_[i];
        const Finger& b = fingers_[i + 1];
        const cv::Point2d dir = unit(a.axis_dir + b.axis_dir);
        const cv::Point2d pa = a.base - a.axis_dir * 0.3, pb = b.base - b.axis_dir * 0.3;
        const cv::Point quad[4] = {to_px(pa), to_px(pb), to_px(pb + dir * kWebZoneDepth), to_px(pa + dir * kWebZoneDepth)};
        cv::fillConvexPoly(web_zone, quad, 4, cv::Scalar(255), cv::LINE_8);
    }
    close_in(web_zone, kWebClose, pack(INTERDIGITAL, kPalm));

    // Thumb-index web, and the place where the thumb's outer edge runs into the thenar.
    const Finger& thumb = fingers_[0];
    cv::Mat thumb_zone = cv::Mat::zeros(labels_.size(), CV_8U);
    cv::circle(thumb_zone, to_px(thumb_web()), std::max(2, cvRound(px_len(1.5))), cv::Scalar(255), cv::FILLED, cv::LINE_8);
    close_in(thumb_zone, kThumbWebClose, pack(THENAR, kPalm));
    {
        const cv::Point2d palm_mid = anat(6.2, 13.5);
        cv::Point2d out_dir = thumb.across;
        if (out_dir.dot(thumb.base - palm_mid) < 0) out_dir = out_dir * -1.0;
        const cv::Point2d centre = thumb.base + out_dir * (thumb.width * 0.5) - thumb.axis_dir * 0.4;
        cv::Mat base_zone = cv::Mat::zeros(labels_.size(), CV_8U);
        cv::circle(base_zone, to_px(centre), std::max(2, cvRound(px_len(1.4))), cv::Scalar(255), cv::FILLED, cv::LINE_8);
        close_in(base_zone, kThumbBaseClose, pack(THENAR, kPalm));
    }

    // Take the corners and one-pixel steps off the outline. Straight edges stay where they are.
    cv::Mat soft;
    mask.convertTo(soft, CV_32F, 1.0 / 255);
    cv::GaussianBlur(soft, soft, cv::Size(0, 0), std::max(1.0, px_len(kEdgeSmooth)));
    cv::compare(soft, 0.5f, mask, cv::CMP_GE);
    soft.release();

    labels_.setTo(0, ~mask);
    cv::Mat known;
    cv::compare(labels_, 0, known, cv::CMP_GT);
    cv::Mat added = mask & ~known;
    if (cv::countNonZero(added) == 0) return;

    // New pixels take the label of the nearest old one. distanceTransform numbers the zero
    // pixels 1, 2, ... in raster order; `values` lists the labels in the same order.
    cv::Mat src(labels_.size(), CV_8U, cv::Scalar(255)), dist, nearest;
    src.setTo(0, known);
    cv::distanceTransform(src, dist, nearest, cv::DIST_L2, 5, cv::DIST_LABEL_PIXEL);
    dist.release();
    std::vector<uint8_t> values;
    values.reserve(static_cast<size_t>(cv::countNonZero(known)) + 1);
    values.push_back(0);
    for (int y = 0; y < labels_.rows; ++y) {
        const uint8_t* lab = labels_.ptr<uint8_t>(y);
        const uint8_t* kn = known.ptr<uint8_t>(y);
        for (int x = 0; x < labels_.cols; ++x)
            if (kn[x]) values.push_back(lab[x]);
    }
    for (int y = 0; y < labels_.rows; ++y) {
        const uint8_t* ad = added.ptr<uint8_t>(y);
        const int* near_idx = nearest.ptr<int>(y);
        uint8_t* lab = labels_.ptr<uint8_t>(y);
        for (int x = 0; x < labels_.cols; ++x)
            if (ad[x] && near_idx[x] > 0 && near_idx[x] < static_cast<int>(values.size())) lab[x] = values[near_idx[x]];
    }
}

void PalmPrint::rasterize() {
    const int width = std::max(1, cvRound(bounds_.width * scale_) + margin_ * 2);
    const int height = std::max(1, cvRound(bounds_.height * scale_) + margin_ * 2);
    labels_ = cv::Mat::zeros(height, width, CV_8U);
    creases_ = cv::Mat::zeros(height, width, CV_8U);

    const std::vector<cv::Point> palm_px = palm_outline_px();
    cv::Mat palm_mask = cv::Mat::zeros(labels_.size(), CV_8U);
    cv::fillPoly(palm_mask, std::vector<std::vector<cv::Point>>{palm_px}, cv::Scalar(255), cv::LINE_8);
    labels_.setTo(pack(CENTRAL, kPalm), palm_mask);

    cv::Mat shape(labels_.size(), CV_8U);
    auto paint_palm = [&](int region) {
        cv::bitwise_and(shape, palm_mask, shape);
        labels_.setTo(pack(region, kPalm), shape);
        shape.setTo(0);
    };
    shape.setTo(0);
    fill_ellipse(shape, {9.05, 14.35}, 2.05, 3.35, 78);
    paint_palm(HYPOTHENAR);
    const cv::Point inter_px[] = {
        to_px(anat(3.70, 9.15)), to_px(anat(9.55, 9.55)), to_px(anat(9.35, 11.25)), to_px(anat(4.15, 11.05))
    };
    cv::fillConvexPoly(shape, inter_px, 4, cv::Scalar(255), cv::LINE_8);
    paint_palm(INTERDIGITAL);
    fill_ellipse(shape, {3.15, 14.25}, 2.25, 3.15, 68);
    paint_palm(THENAR);
    const cv::Point wrist_px[] = {
        to_px(anat(3.15, 16.7)), to_px(anat(9.55, 16.7)), to_px(anat(9.45, 19.4)), to_px(anat(3.35, 19.4))
    };
    cv::fillConvexPoly(shape, wrist_px, 4, cv::Scalar(255), cv::LINE_8);
    paint_palm(WRIST);

    for (int i = 0; i < kFingers; ++i) {
        const Finger& f = fingers_[i];
        auto width_at = [&](double s) {
            return f.width * (1.0 - 0.14 * std::clamp(s / f.length, 0.0, 1.0));
        };
        add_segment(kPalm, i == 0 ? THENAR : INTERDIGITAL, f.base - f.axis_dir * 0.7, f.base,
            width_at(0), width_at(0), false);
        for (int s = 0; s < f.segments; ++s) {
            int region = s == 0 ? PROXIMAL : (s == f.segments - 1 ? DISTAL : MIDDLE);
            cv::Point2d a = f.base + f.axis_dir * f.seg_at[s];
            cv::Point2d b = f.base + f.axis_dir * f.seg_at[s + 1];
            add_segment(i, region, a, b, width_at(f.seg_at[s]), width_at(f.seg_at[s + 1]), region == DISTAL);
        }
        // The thumb's base crease sits on the thenar; its ulnar end stops short of the life line.
        add_joint_crease(f, 0.0, 0.16, rng_.uniform(-0.12, 0.12), i == 0 ? 0.45 : 0.70);
        if (f.segments == 3) {
            double pip = f.seg_at[1];
            add_joint_crease(f, pip - 0.14, 0.11, rng_.uniform(-0.08, 0.08));
            add_joint_crease(f, pip + 0.06, 0.2, rng_.uniform(-0.1, 0.1));
            if (f.pip_lines >= 3)
                add_joint_crease(f, pip + 0.24, 0.07, rng_.uniform(-0.05, 0.05));
            add_joint_crease(f, f.seg_at[2], 0.13, rng_.uniform(-0.08, 0.08));
        } else {
            add_joint_crease(f, f.seg_at[1] - 0.1, 0.12, rng_.uniform(-0.08, 0.08));
            add_joint_crease(f, f.seg_at[1] + 0.12, 0.17, rng_.uniform(-0.08, 0.08));
        }
    }

    soften_outline();

    // Palm creases draw from their own stream so editing them leaves the ridge noise alone.
    cv::RNG lines(stream_seed(0));
    add_principal_lines(lines);
    auto jitter = [&](const cv::Point2d& p, double amount) {
        return p + cv::Point2d(lines.uniform(-amount, amount), lines.uniform(-amount, amount));
    };
    // Wrist crease.
    add_curve({jitter(anat(3.4, 17.25), 0.08), jitter(anat(5.0, 17.6), 0.08), jitter(anat(6.4, 17.7), 0.08),
        jitter(anat(7.9, 17.55), 0.08), jitter(anat(9.55, 17.2), 0.06)}, 0.04, 0.1, 0.03, lines);

    for (int n = 0; n < 9; ++n) {
        bool thenar = n < 5;
        cv::Point2d a = thenar ? cv::Point2d(lines.uniform(2.1, 4.0), lines.uniform(12.2, 16.2))
                               : cv::Point2d(lines.uniform(4.4, 8.8), lines.uniform(9.5, 11.0));
        cv::Point2d c = a + cv::Point2d(lines.uniform(0.5, 1.6), lines.uniform(-0.45, 0.55));
        cv::Point2d b = (a + c) * 0.5 + cv::Point2d(lines.uniform(-0.25, 0.25), lines.uniform(-0.3, 0.3));
        add_curve({anat(a), anat(b), anat(c)}, 0.02, 0.04, 0.02, lines);
    }

    if (with_creases_)
        for (const auto& stroke : strokes_)
            for (size_t i = 0; i < stroke.pts.size(); ++i)
                cv::circle(creases_, stroke.pts[i], stroke.radii[i], cv::Scalar(255), cv::FILLED, cv::LINE_8);
    creases_.setTo(0, labels_ == 0);
}

double PalmPrint::finger_field(const Finger& f, int region, const cv::Point2d& p) const {
    cv::Point2d rel = p - f.base;
    double along = rel.dot(f.axis_dir);
    double u = std::clamp(rel.dot(f.across) / (f.width * 0.5), -1.2, 1.2);
    double across = f.axis + CV_PI / 2.0;
    // Fine waves (wavelength 0.6-1.2 cm, under 0.1 rad) so pads and phalanges are not textbook-clean.
    for (int k = 0; k < 3; ++k)
        across += f.waves[k].z * std::sin(f.waves[k].x * p.x + f.waves[k].y * p.y + f.wave_phase[k]);
    if (region != DISTAL)
        for (int k = 0; k < 2; ++k)
            across += f.bends[k].z * std::sin(f.bends[k].x * p.x + f.bends[k].y * p.y + f.bend_phase[k]);
    // Middle and proximal phalanges are parallel ridges across the finger, not a fingerprint
    // flow. The crossing horizontal and vertical lines are drawn separately on the height map.
    if (region == MIDDLE) return across + f.slope + 0.18 * u;
    if (region == PROXIMAL) return across + 0.5 * f.slope + f.prox_bow * u;

    const double bend = std::sin(std::clamp(u, -1.0, 1.0) * CV_PI / 2.0);
    if (f.pattern == ARCH || f.pattern == TENTED_ARCH) {
        double start = f.seg_at[f.segments - 1];
        double v = (along - start) / std::max(0.2, f.length - start);
        double k = f.pattern == TENTED_ARCH ? 3.2 : 2.0;
        double alpha = std::max(0.0, k - k * (1.0 - v) / 0.8);
        return across + std::atan(alpha) * bend;
    }

    double theta = across + singularity(p, f.cores, f.n_core, f.deltas, f.n_delta, f.pattern);
    // Above the loop head or whorl the ridges follow the rounded tip (same sign as the arch
    // branch). Start 0.2 cm above the core so the head itself keeps its shape.
    cv::Point2d core = f.n_core == 2 ? (f.cores[0] + f.cores[1]) * 0.5 : f.cores[0];
    double core_along = (core - f.base).dot(f.axis_dir) + 0.2;
    double v = smoothstep((along - core_along) / std::max(0.2, f.length - core_along));
    theta += f.tip_arch * v * bend;
    // A whorl is a spiral, not a bullseye: a constant offset on the ring angle near the core.
    if (f.twist != 0) theta += f.twist * std::exp(-norm2d(p - core) / 0.35);
    return theta;
}

double PalmPrint::palm_field(int region, const cv::Point2d& p) const {
    switch (region) {
    case INTERDIGITAL: {
        // Each digital triradius pairs with a virtual core inside its finger. An interdigital
        // loop adds a core just below the finger gap and a triradius under it, so the loop
        // opens towards the gap.
        cv::Point2d cores[7], deltas[7];
        int n = 0;
        for (int i = 0; i < 4; ++i, ++n) {
            cores[n] = tri_[i] + cv::Point2d(0, -3.2);
            deltas[n] = tri_[i];
        }
        for (int k = 0; k < 3; ++k) {
            if (!inter_loop_[k]) continue;
            const cv::Point2d gap = (fingers_[k + 1].base + fingers_[k + 2].base) * 0.5;
            cores[n] = gap + cv::Point2d(0, kLoopCoreDepth);
            deltas[n] = gap + cv::Point2d(0, kLoopDeltaDepth);
            ++n;
        }
        return sherlock(p, cores, n, deltas, n, 0.0);
    }
    case THENAR: {
        if (!thenar_whorl_) {
            cv::Point2d c = fingers_[0].base + fingers_[0].axis_dir * kThenarArcCentre;
            return std::atan2(p.y - c.y, p.x - c.x) + CV_PI / 2.0;
        }
        const double tilt = 1.05;
        cv::Point2d d = p - thenar_core_;
        double ex = d.x * std::cos(tilt) + d.y * std::sin(tilt);
        double ey = -d.x * std::sin(tilt) + d.y * std::cos(tilt);
        return std::atan2(ey / (0.55 * 0.55), ex) + tilt + CV_PI / 2.0;
    }
    case HYPOTHENAR: {
        cv::Point2d c = hypo_pattern_ == ARCH ? anat(12.0, 19.5) : anat(10.9, 15.2);
        return std::atan2(p.y - c.y, p.x - c.x) + CV_PI / 2.0;
    }
    case WRIST: {
        cv::Point2d core = tri_[4] + cv::Point2d(0, 3.9);
        return sherlock(p, &core, 1, &tri_[4], 1, 0.0);
    }
    default:
        return central_angle_;
    }
}

void PalmPrint::build_orientation() {
    orientation_ = cv::Mat::zeros(labels_.size(), CV_32F);
    // How far the palm's blended fields agree (255 = fully, also on the fingers, whose fields
    // are not blended); relax_orientation() lets the flow go where they cancel.
    flow_agree_ = cv::Mat::zeros(labels_.size(), CV_8U);
    cv::Mat warp(7, 5, CV_32F);
    rng_.fill(warp, cv::RNG::UNIFORM, -0.14, 0.14);
    cv::resize(warp, warp, labels_.size(), 0, 0, cv::INTER_CUBIC);

    // Palm regions meet without seams: blend their fields in doubled-angle space
    // with weights from blurred region masks.
    const int palm_regions[] = {INTERDIGITAL, THENAR, HYPOTHENAR, CENTRAL, WRIST};
    constexpr int kPalmRegions = 5;
    cv::Mat weights[kPalmRegions];
    for (int k = 0; k < kPalmRegions; ++k) {
        cv::Mat mask(labels_.size(), CV_32F, cv::Scalar(0));
        for (int y = 0; y < labels_.rows; ++y) {
            const uint8_t* lab = labels_.ptr<uint8_t>(y);
            float* m = mask.ptr<float>(y);
            for (int x = 0; x < labels_.cols; ++x)
                if (lab[x] && region_of(lab[x]) == palm_regions[k]) m[x] = 1.f;
        }
        cv::GaussianBlur(mask, weights[k], cv::Size(0, 0), px(0.5));
    }

    cv::parallel_for_(cv::Range(0, labels_.rows), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const uint8_t* lab = labels_.ptr<uint8_t>(y);
            const float* wp = warp.ptr<float>(y);
            float* ang = orientation_.ptr<float>(y);
            uint8_t* agree = flow_agree_.ptr<uint8_t>(y);
            for (int x = 0; x < labels_.cols; ++x) {
                if (!lab[x]) continue;
                const int region = region_of(lab[x]);
                const int finger = finger_of(lab[x]);
                const cv::Point2d p = to_cm(x, y);
                double theta;
                agree[x] = 255;
                if (region <= PROXIMAL && finger < kFingers) {
                    theta = finger_field(fingers_[finger], region, p);
                } else {
                    double c2 = 0, s2 = 0, total = 0;
                    for (int k = 0; k < kPalmRegions; ++k) {
                        double w = weights[k].at<float>(y, x);
                        if (w < 0.002) continue;
                        double t = palm_field(palm_regions[k], p);
                        c2 += w * std::cos(2 * t);
                        s2 += w * std::sin(2 * t);
                        total += w;
                    }
                    theta = 0.5 * std::atan2(s2, c2);
                    if (total > 0) agree[x] = static_cast<uint8_t>(std::min(255.0, 255.0 * std::hypot(c2, s2) / total));
                }
                ang[x] = static_cast<float>(warp_angle(p, theta) + wp[x]);
            }
        }
    });
    warp.release();
    for (auto& w : weights) w.release();
    relax_orientation();
    flow_agree_.release();
}

// Takes the seams out of the ridge flow (see kRelaxCell and after) and bends it onto the guide
// lines. The distal pads keep their designed patterns exactly and act as fixed boundary values.
void PalmPrint::relax_orientation() {
    const int rows = labels_.rows, cols = labels_.cols;
    const int step = std::max(1, cvRound(px(kRelaxCell)));
    const int ch = (rows + step - 1) / step, cw = (cols + step - 1) / step;
    const double cell_cm = step / scale_;

    // Designed flow per cell: mean doubled-angle vector, share of the cell on the hand, whether
    // the cell is (mostly) distal pad, how far the palm's blended fields agree there, and which
    // separately built field it belongs to (each phalanx its own, the palm one).
    cv::Mat c0(ch, cw, CV_32F, cv::Scalar(0)), s0(ch, cw, CV_32F, cv::Scalar(0));
    cv::Mat cover(ch, cw, CV_32F, cv::Scalar(0)), pad(ch, cw, CV_32F, cv::Scalar(0)), agree(ch, cw, CV_32F, cv::Scalar(0));
    cv::Mat field_lo(ch, cw, CV_8U, cv::Scalar(255)), field_hi(ch, cw, CV_8U, cv::Scalar(0));
    cv::parallel_for_(cv::Range(0, ch), [&](const cv::Range& range) {
        for (int cy = range.start; cy < range.end; ++cy) {
            float* c = c0.ptr<float>(cy);
            float* s = s0.ptr<float>(cy);
            float* m = cover.ptr<float>(cy);
            float* d = pad.ptr<float>(cy);
            float* ag = agree.ptr<float>(cy);
            uint8_t* lo = field_lo.ptr<uint8_t>(cy);
            uint8_t* hi = field_hi.ptr<uint8_t>(cy);
            for (int y = cy * step; y < std::min(rows, (cy + 1) * step); ++y) {
                const uint8_t* lab = labels_.ptr<uint8_t>(y);
                const float* ang = orientation_.ptr<float>(y);
                const uint8_t* fa = flow_agree_.ptr<uint8_t>(y);
                for (int x = 0; x < cols; ++x) {
                    if (!lab[x]) continue;
                    const int cx = x / step;
                    c[cx] += std::cos(2.f * ang[x]);
                    s[cx] += std::sin(2.f * ang[x]);
                    m[cx] += 1.f;
                    ag[cx] += fa[x] / 255.f;
                    if (region_of(lab[x]) == DISTAL) d[cx] += 1.f;
                    const uint8_t field = region_of(lab[x]) <= PROXIMAL && finger_of(lab[x]) < kFingers ? lab[x] : 200;
                    lo[cx] = std::min(lo[cx], field);
                    hi[cx] = std::max(hi[cx], field);
                }
            }
        }
    });

    // Cells within kRelaxBorder of a line where two separately built fields meet.
    cv::Mat border(ch, cw, CV_8U, cv::Scalar(0));
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x) {
            const uint8_t hi = field_hi.at<uint8_t>(y, x);
            if (!hi) continue;
            bool edge = field_lo.at<uint8_t>(y, x) != hi;
            if (x + 1 < cw && field_hi.at<uint8_t>(y, x + 1) && field_hi.at<uint8_t>(y, x + 1) != hi) edge = true;
            if (y + 1 < ch && field_hi.at<uint8_t>(y + 1, x) && field_hi.at<uint8_t>(y + 1, x) != hi) edge = true;
            if (edge) border.at<uint8_t>(y, x) = 255;
        }
    {
        const int r = std::max(1, cvRound(kRelaxBorder / cell_cm));
        cv::dilate(border, border, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * r + 1, 2 * r + 1)));
    }

    // Near such a line the design is kept only as far as it agrees with itself around the cell:
    // |mean doubled-angle vector| over kRelaxWindow, 1 in a smooth flow, towards 0 across a
    // seam. On the palm it is kept as far as the blended fields agree. The singular points of
    // one field (triradii, loop cores) lie inside it and stay as designed.
    const double window = std::max(0.8, kRelaxWindow / cell_cm);
    cv::Mat bc, bs, bm;
    cv::GaussianBlur(c0, bc, cv::Size(0, 0), window);
    cv::GaussianBlur(s0, bs, cv::Size(0, 0), window);
    cv::GaussianBlur(cover, bm, cv::Size(0, 0), window);
    const double sigma = std::max(0.8, kRelaxStep / cell_cm);
    const double hold_full = std::pow(sigma * cell_cm / kRelaxLength, 2);
    const double free_at = kRelaxFree, held_at = kRelaxHeld;
    const double blend_free = kBlendFree, blend_held = kBlendHeld;
    cv::Mat hold(ch, cw, CV_32F, cv::Scalar(0)), pinned(ch, cw, CV_8U, cv::Scalar(0));
    long long cells = 0, freed = 0;
    for (int y = 0; y < ch; ++y) {
        float* c = c0.ptr<float>(y);
        float* s = s0.ptr<float>(y);
        float* m = cover.ptr<float>(y);
        const float* d = pad.ptr<float>(y);
        float* h = hold.ptr<float>(y);
        uint8_t* pin = pinned.ptr<uint8_t>(y);
        for (int x = 0; x < cw; ++x) {
            if (m[x] <= 0) continue;
            double keep = smoothstep((agree.at<float>(y, x) / m[x] - blend_free) / (blend_held - blend_free));
            if (border.at<uint8_t>(y, x)) {
                const double coherence = std::hypot(bc.at<float>(y, x), bs.at<float>(y, x)) / std::max(1e-6f, bm.at<float>(y, x));
                keep = std::min(keep, smoothstep((coherence - free_at) / (held_at - free_at)));
            }
            h[x] = static_cast<float>(hold_full * keep);
            pin[x] = d[x] > 0.5f * m[x];
            ++cells;
            if (!pin[x] && keep < 0.5) ++freed;
            const double n = std::hypot(c[x], s[x]);
            if (n > 1e-6) {
                c[x] = static_cast<float>(c[x] / n);
                s[x] = static_cast<float>(s[x] / n);
            } else {
                c[x] = 1.f;
                s[x] = 0.f;
            }
            m[x] /= static_cast<float>(step * step);
        }
    }

    // Guide lines: per cell the nearest line's direction, weighted by distance and by how
    // closely the designed flow already follows it. Guides come in px of a reference image.
    cv::Mat gc(ch, cw, CV_32F, cv::Scalar(0)), gs(ch, cw, CV_32F, cv::Scalar(0));
    long long guided = 0;
    if (!guides_.empty() && guide_px_per_cm_ > 0) {
        cv::Mat gw(ch, cw, CV_32F, cv::Scalar(0));
        const double ref_margin = std::max(8.0, std::round(0.45 * guide_px_per_cm_));   // margin_ of that image
        auto to_cell = [&](const cv::Point2d& q) {
            const double xl = guide_right_ ? guide_width_ - 1 - q.x : q.x;
            const double X = (xl - ref_margin) / guide_px_per_cm_ * scale_ + margin_;
            const double Y = (q.y - ref_margin) / guide_px_per_cm_ * scale_ + margin_;
            return cv::Point2d((X + 0.5) / step - 0.5, (Y + 0.5) / step - 0.5);
        };
        for (const Guide& g : guides_) {
            const double reach = std::max(0.5, g.reach_cm / cell_cm);
            const int box = cvCeil(2.5 * reach);
            for (size_t i = 0; i + 1 < g.pts.size(); ++i) {
                const cv::Point2d a = to_cell(g.pts[i]), b = to_cell(g.pts[i + 1]);
                const double vx = b.x - a.x, vy = b.y - a.y, vv = vx * vx + vy * vy;
                if (vv < 1e-12) continue;
                const double doubled = 2.0 * std::atan2(vy, vx);
                const float tc = static_cast<float>(std::cos(doubled)), ts = static_cast<float>(std::sin(doubled));
                const int xa = std::max(0, cvFloor(std::min(a.x, b.x)) - box), xb = std::min(cw - 1, cvCeil(std::max(a.x, b.x)) + box);
                const int ya = std::max(0, cvFloor(std::min(a.y, b.y)) - box), yb = std::min(ch - 1, cvCeil(std::max(a.y, b.y)) + box);
                for (int y = ya; y <= yb; ++y)
                    for (int x = xa; x <= xb; ++x) {
                        const double t = std::clamp(((x - a.x) * vx + (y - a.y) * vy) / vv, 0.0, 1.0);
                        const double d = std::hypot(x - (a.x + vx * t), y - (a.y + vy * t)) / reach;
                        const float w = static_cast<float>(std::clamp(g.strength, 0.0, 1.0) * std::exp(-d * d));
                        if (w > gw.at<float>(y, x)) {
                            gw.at<float>(y, x) = w;
                            gc.at<float>(y, x) = tc;
                            gs.at<float>(y, x) = ts;
                        }
                    }
            }
        }
        const double pull = kGuidePull, agree_full = kGuideAgree;
        for (int y = 0; y < ch; ++y)
            for (int x = 0; x < cw; ++x) {
                float& w = gw.at<float>(y, x);
                if (w <= 0 || cover.at<float>(y, x) <= 0 || pinned.at<uint8_t>(y, x)) {
                    gc.at<float>(y, x) = gs.at<float>(y, x) = 0.f;
                    continue;
                }
                const double agree = c0.at<float>(y, x) * gc.at<float>(y, x) + s0.at<float>(y, x) * gs.at<float>(y, x);
                w *= static_cast<float>(pull * smoothstep(agree / agree_full));
                if (w > 0.25f * pull) ++guided;
                gc.at<float>(y, x) *= w;
                gs.at<float>(y, x) *= w;
            }
    }

    cv::Mat vc = c0.clone(), vs = s0.clone(), wc, ws;
    vc.setTo(0, cover <= 0);
    vs.setTo(0, cover <= 0);
    const int passes = kRelaxPasses;
    for (int pass = 0; pass < passes; ++pass) {
        cv::multiply(vc, cover, wc);
        cv::multiply(vs, cover, ws);
        cv::GaussianBlur(wc, wc, cv::Size(0, 0), sigma);
        cv::GaussianBlur(ws, ws, cv::Size(0, 0), sigma);
        for (int y = 0; y < ch; ++y) {
            const float* m = cover.ptr<float>(y);
            const uint8_t* pin = pinned.ptr<uint8_t>(y);
            const float* c = c0.ptr<float>(y);
            const float* s = s0.ptr<float>(y);
            const float* h = hold.ptr<float>(y);
            const float* gx = gc.ptr<float>(y);
            const float* gy = gs.ptr<float>(y);
            const float* sc = wc.ptr<float>(y);
            const float* ss = ws.ptr<float>(y);
            float* oc = vc.ptr<float>(y);
            float* os = vs.ptr<float>(y);
            for (int x = 0; x < cw; ++x) {
                if (m[x] <= 0) continue;
                if (pin[x]) {
                    oc[x] = c[x];
                    os[x] = s[x];
                    continue;
                }
                double n = std::hypot(sc[x], ss[x]);
                double a = n > 1e-9 ? sc[x] / n : c[x], b = n > 1e-9 ? ss[x] / n : s[x];
                a += h[x] * c[x] + gx[x];
                b += h[x] * s[x] + gy[x];
                n = std::hypot(a, b);
                oc[x] = n > 1e-9 ? static_cast<float>(a / n) : c[x];
                os[x] = n > 1e-9 ? static_cast<float>(b / n) : s[x];
            }
        }
    }

    // Back to full size: bilinear in the doubled-angle vectors (cells off the hand are zero and
    // only shorten the sum). Distal pads keep the designed angle.
    cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const uint8_t* lab = labels_.ptr<uint8_t>(y);
            float* ang = orientation_.ptr<float>(y);
            const double fy = std::clamp((y + 0.5) / step - 0.5, 0.0, ch - 1.0);
            const int y0 = std::min(ch - 1, static_cast<int>(fy)), y1 = std::min(ch - 1, y0 + 1);
            const float ty = static_cast<float>(fy - y0);
            const float* c_a = vc.ptr<float>(y0);
            const float* c_b = vc.ptr<float>(y1);
            const float* s_a = vs.ptr<float>(y0);
            const float* s_b = vs.ptr<float>(y1);
            for (int x = 0; x < cols; ++x) {
                if (!lab[x] || region_of(lab[x]) == DISTAL) continue;
                const double fx = std::clamp((x + 0.5) / step - 0.5, 0.0, cw - 1.0);
                const int x0 = std::min(cw - 1, static_cast<int>(fx)), x1 = std::min(cw - 1, x0 + 1);
                const float tx = static_cast<float>(fx - x0);
                const float c = (c_a[x0] * (1 - tx) + c_a[x1] * tx) * (1 - ty) + (c_b[x0] * (1 - tx) + c_b[x1] * tx) * ty;
                const float s = (s_a[x0] * (1 - tx) + s_a[x1] * tx) * (1 - ty) + (s_b[x0] * (1 - tx) + s_b[x1] * tx) * ty;
                if (c * c + s * s > 1e-8f) ang[x] = 0.5f * std::atan2(s, c);
            }
        }
    });

    char buf[160];
    std::snprintf(buf, sizeof(buf), " grid=%dx%d cell=%.3fcm freed=%.1f%% guides=%d guided=%.2fcm2",
        cw, ch, cell_cm, cells ? 100.0 * freed / cells : 0.0, static_cast<int>(guides_.size()), guided * cell_cm * cell_cm);
    guide_summary_ = buf;
}

void PalmPrint::build_period() {
    period_ = cv::Mat::zeros(labels_.size(), CV_32F);
    cv::Mat low(6, 5, CV_32F);
    rng_.fill(low, cv::RNG::UNIFORM, -1.0, 1.0);
    cv::resize(low, low, labels_.size(), 0, 0, cv::INTER_CUBIC);
    // Relative to the fingertip-scale base period. Palm ridges are about 20-30% coarser than
    // fingertip ridges. Only the distal pads are fine. The middle and proximal phalanges use the
    // palm's 1.25 (2026-12-14: the same ridge width as the palm; the earlier 2.5 was wider).
    const double factor[] = {1.0, 0.95, 1.25, 1.25, 1.2, 1.25, 1.25, 1.27, 1.2};

    // Finer variation on the middle and proximal phalanges, from its own stream.
    cv::RNG segment_rng(stream_seed(7));
    const int cell = std::max(4, cvRound(px(kSegmentPeriodCell)));
    cv::Mat fine(labels_.rows / cell + 3, labels_.cols / cell + 3, CV_32F);
    segment_rng.fill(fine, cv::RNG::UNIFORM, -1.0, 1.0);
    cv::resize(fine, fine, labels_.size(), 0, 0, cv::INTER_CUBIC);
    const double segment_noise = kSegmentPeriodNoise;

    // log(period) and the hand mask, blurred together, give each pixel the geometric mean of
    // the periods around it on the hand.
    cv::Mat covered(labels_.size(), CV_32F, cv::Scalar(0));
    for (int y = 0; y < labels_.rows; ++y) {
        const uint8_t* lab = labels_.ptr<uint8_t>(y);
        const float* noise = low.ptr<float>(y);
        const float* fn = fine.ptr<float>(y);
        float* per = period_.ptr<float>(y);
        float* cov = covered.ptr<float>(y);
        for (int x = 0; x < labels_.cols; ++x) {
            if (!lab[x]) continue;
            const int region = std::clamp(region_of(lab[x]), 0, 8);
            double vary = 0.07 * noise[x];
            if (region == MIDDLE || region == PROXIMAL) vary += segment_noise * fn[x];
            per[x] = static_cast<float>(std::log(base_period_ * factor[region] * (1.0 + vary)));
            cov[x] = 1.f;
        }
    }
    low.release();
    fine.release();
    const double blend = std::max(0.5, px(kPeriodBlend));
    cv::GaussianBlur(period_, period_, cv::Size(0, 0), blend);
    cv::GaussianBlur(covered, covered, cv::Size(0, 0), blend);
    for (int y = 0; y < labels_.rows; ++y) {
        const uint8_t* lab = labels_.ptr<uint8_t>(y);
        const float* cov = covered.ptr<float>(y);
        float* per = period_.ptr<float>(y);
        for (int x = 0; x < labels_.cols; ++x) {
            if (!lab[x]) {
                per[x] = 0.f;
                continue;
            }
            double p = std::exp(per[x] / std::max(cov[x], 1e-4f));
            const int region = region_of(lab[x]);
            const int finger = finger_of(lab[x]);
            // Coarser ridges only in a band on the flexion crease. The rest of the phalanx
            // stays at the palm width. The fingertip is not a fold, so it is left out.
            if ((region == MIDDLE || region == PROXIMAL) && finger < kFingers) {
                const Finger& f = fingers_[finger];
                const double along = (to_cm(x, y) - f.base).dot(f.axis_dir);
                const int s0 = region == MIDDLE ? 1 : 0;
                const double d = std::min(std::abs(along - f.seg_at[s0]), std::abs(along - f.seg_at[s0 + 1]));
                const double band = 1.0 - smoothstep(d / 0.32);
                p *= 1.0 + band * (2.4 / 1.25 - 1.0);
            }
            per[x] = static_cast<float>(std::clamp(p, period_min_, period_max_));
        }
    }
}

void PalmPrint::render_ridges() {
    // Iterative oriented Gabor filtering from noise (as in fp::generate_ridge), but with
    // kernels stretched along the ridge so lines stay continuous, and a soft nonlinearity
    // so the result keeps gray levels.
    const auto t0 = std::chrono::steady_clock::now();
    const int rows = labels_.rows;
    const int cols = labels_.cols;

    cv::Mat active;
    cv::compare(labels_, 0, active, cv::CMP_GT);
    active.setTo(0, creases_);

    std::vector<cv::Mat> kernels(kAngles * kPeriods);
    std::vector<int> halves(kAngles * kPeriods);
    for (int a = 0; a < kAngles; ++a) {
        for (int b = 0; b < kPeriods; ++b) {
            double period = period_min_ + (period_max_ - period_min_) * (b + 0.5) / kPeriods;
            double ridge = CV_PI * (a + 0.5) / kAngles;
            double sigma = 0.42 * period;
            double gamma = 0.55;
            int half = cvCeil(2.4 * sigma / gamma);
            cv::Mat k = cv::getGaborKernel(cv::Size(2 * half + 1, 2 * half + 1), sigma,
                ridge + CV_PI / 2.0, period, gamma, 0, CV_32F);
            k -= cv::mean(k)[0];
            // Unit answer to a ridge pattern of the kernel's own direction and period. The one gain
            // per pass below then drives every region alike. Unit energy (the 2026-10-26 version)
            // still left the answer growing with the period: the 2.5x phalanges came out saturated
            // (RMS 0.92, flat-topped) and the fingertip pads under-driven (0.64: thin ridges, pores
            // missing in patches).
            {
                // getGaborKernel: carrier cos(2 pi xr / period), xr = x cos(theta) + y sin(theta),
                // stored point-mirrored (the kernel is even, so that does not matter).
                const double ct = std::cos(ridge + CV_PI / 2.0), st = std::sin(ridge + CV_PI / 2.0);
                double answer = 0;
                for (int y = -half; y <= half; ++y) {
                    const float* row = k.ptr<float>(half - y);
                    for (int x = -half; x <= half; ++x)
                        answer += row[half - x] * std::cos(2 * CV_PI * (x * ct + y * st) / period);
                }
                k /= std::max(1e-12, answer);
            }
            kernels[a * kPeriods + b] = k;
            halves[a * kPeriods + b] = half;
        }
    }

    cv::Mat bins(labels_.size(), CV_16U, cv::Scalar(0));
    for (int y = 0; y < rows; ++y) {
        const uchar* act = active.ptr<uchar>(y);
        const float* ang = orientation_.ptr<float>(y);
        const float* per = period_.ptr<float>(y);
        uint16_t* bin = bins.ptr<uint16_t>(y);
        for (int x = 0; x < cols; ++x) {
            if (!act[x]) continue;
            double t = std::fmod(static_cast<double>(ang[x]), CV_PI);
            if (t < 0) t += CV_PI;
            int a = std::min(kAngles - 1, static_cast<int>(t / CV_PI * kAngles));
            int b = static_cast<int>((per[x] - period_min_) / (period_max_ - period_min_) * kPeriods);
            bin[x] = static_cast<uint16_t>(a * kPeriods + std::clamp(b, 0, kPeriods - 1));
        }
    }

    cv::Mat cur(labels_.size(), CV_32F);
    rng_.fill(cur, cv::RNG::UNIFORM, -1.0, 1.0);
    cur.setTo(0, active == 0);
    cv::Mat next(labels_.size(), CV_32F, cv::Scalar(0));

    for (int iter = 0; iter < kIterations; ++iter) {
        cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const uchar* act = active.ptr<uchar>(y);
                const uint16_t* bin = bins.ptr<uint16_t>(y);
                float* out = next.ptr<float>(y);
                for (int x = 0; x < cols; ++x) {
                    if (!act[x]) {
                        out[x] = 0;
                        continue;
                    }
                    const cv::Mat& k = kernels[bin[x]];
                    const int h = halves[bin[x]];
                    const int y0 = std::max(0, y - h), y1 = std::min(rows - 1, y + h);
                    const int x0 = std::max(0, x - h), x1 = std::min(cols - 1, x + h);
                    float sum = 0;
                    for (int yy = y0; yy <= y1; ++yy) {
                        const float* src = cur.ptr<float>(yy) + x0;
                        const float* kr = k.ptr<float>(yy - y + h) + (x0 - x + h);
                        for (int i = 0, n = x1 - x0; i <= n; ++i) sum += src[i] * kr[i];
                    }
                    out[x] = sum;
                }
            }
        });

        double sq = 0;
        long long count = 0;
        for (int y = 0; y < rows; ++y) {
            const uchar* act = active.ptr<uchar>(y);
            const float* v = next.ptr<float>(y);
            for (int x = 0; x < cols; ++x)
                if (act[x]) {
                    sq += static_cast<double>(v[x]) * v[x];
                    ++count;
                }
        }
        const double gain = kRidgeDrive / std::sqrt(std::max(1e-12, sq / std::max(1LL, count)));
        for (int y = 0; y < rows; ++y) {
            const float* v = next.ptr<float>(y);
            float* c = cur.ptr<float>(y);
            for (int x = 0; x < cols; ++x) c[x] = static_cast<float>(std::tanh(v[x] * gain));
        }
        std::cout << "ridge pass " << iter + 1 << "/" << kIterations << " (" << seconds_since(t0) << " s)" << std::endl;
    }
    ridges_ = cur;
}

void PalmPrint::composite() {
    cv::Mat hand;
    cv::compare(labels_, 0, hand, cv::CMP_GT);
    cv::Mat edge_dist;
    cv::distanceTransform(hand, edge_dist, cv::DIST_L2, 3);

    cv::Mat grain(labels_.size(), CV_32F);
    rng_.fill(grain, cv::RNG::UNIFORM, 0.0, 1.0);
    cv::Mat blotch(9, 6, CV_32F);
    rng_.fill(blotch, cv::RNG::UNIFORM, 0.0, 1.0);
    cv::resize(blotch, blotch, labels_.size(), 0, 0, cv::INTER_CUBIC);
    cv::Mat rim(labels_.size(), CV_32F);
    rng_.fill(rim, cv::RNG::UNIFORM, 0.0, 1.0);
    cv::GaussianBlur(rim, rim, cv::Size(0, 0), std::max(1.0, px(0.08)));
    cv::normalize(rim, rim, -1.0, 1.0, cv::NORM_MINMAX, -1, hand);

    const double fade = px(0.15);
    cv::Mat ink(labels_.size(), CV_32F, cv::Scalar(0));
    for (int y = 0; y < labels_.rows; ++y) {
        const uchar* h = hand.ptr<uchar>(y);
        const float* v = ridges_.ptr<float>(y);
        const float* g = grain.ptr<float>(y);
        const float* bl = blotch.ptr<float>(y);
        const float* e = edge_dist.ptr<float>(y);
        const float* r = rim.ptr<float>(y);
        float* out = ink.ptr<float>(y);
        for (int x = 0; x < labels_.cols; ++x) {
            if (!h[x]) continue;
            double i = smoothstep((v[x] + 0.15) / 0.65);
            i *= 0.8 + 0.2 * g[x];
            i *= 0.78 + 0.22 * bl[x];
            i *= smoothstep(e[x] / fade + 0.45 * r[x]);
            out[x] = static_cast<float>(i);
        }
    }

    // Ridges stop short of the crease wall in broken, uneven ends.
    cv::Mat band = cv::Mat::zeros(labels_.size(), CV_8U);
    for (const auto& stroke : strokes_)
        for (size_t i = 0; i < stroke.pts.size(); ++i) {
            int reach = stroke.ragged + cvRound(base_period_ * rng_.uniform(0.2, 1.2));
            cv::circle(band, stroke.pts[i], stroke.radii[i] + reach, cv::Scalar(255), cv::FILLED, cv::LINE_8);
        }
    cv::Mat broken(labels_.size(), CV_32F);
    rng_.fill(broken, cv::RNG::UNIFORM, 0.0, 1.0);
    cv::GaussianBlur(broken, broken, cv::Size(0, 0), base_period_ * 0.5);
    cv::Scalar broken_mean = cv::mean(broken);
    cv::Mat ragged = (broken > broken_mean[0]) & band;
    ink.setTo(0, creases_);
    // The band still draws from rng_ without creases, keeping the draw count up to here; the pore
    // loop below depends on the crease mask, so its draws (and the pores) differ anyway.
    if (with_creases_) ink.setTo(0, ragged);

    cv::Mat ridge_bin = (ridges_ > 0.3f) & hand;
    ridge_bin.setTo(0, creases_);
    cv::Mat dist;
    cv::distanceTransform(ridge_bin, dist, cv::DIST_L2, 3);
    // Pores: one candidate per cell of the pore spacing, at the cell's most central ridge
    // pixel, skipped when it would crowd an already placed neighbour.
    // Fractional cell size: rounding to whole pixels would merge nearby spacings (at 500 dpi
    // 0.028-0.031 cm all round to 6 px), so cell edges are floor(i * cell).
    const double cell = std::max(2.0, px(pore_spacing_cm_));
    auto edge = [&](int i) { return static_cast<int>(std::floor(i * cell)); };
    // Pore radius is 1 px (sometimes 2). It used to grow with dpi/500 so a 1000 dpi pore kept
    // the 500 dpi physical size, and on the bump that read as too big. dpi/1000 leaves 500 and
    // 600 dpi unchanged and halves the 1000 dpi radius.
    const int grow = std::max(1, cvRound(dpi_ / 1000.0));
    const int radius = base_period_ >= 8 ? grow : 0;
    const float center = static_cast<float>(std::max(1.0, base_period_ * 0.2));
    const int gx = cvCeil(ink.cols / cell), gy = cvCeil(ink.rows / cell);
    std::vector<cv::Point> placed(static_cast<size_t>(gx) * gy, cv::Point(-1, -1));
    const double min_gap2 = std::pow(0.6 * cell, 2);
    int pores = 0, distal_pores = 0;
    pores_ = cv::Mat::zeros(labels_.size(), CV_8U);
    for (int cy = 0; cy < (with_pores_ ? gy : 0); ++cy) {
        for (int cx = 0; cx < gx; ++cx) {
            // A random pixel near the ridge centre, not the exact centre, so pores do not
            // line up like stitching.
            float top = center;
            for (int y = edge(cy); y < std::min(ink.rows, edge(cy + 1)); ++y) {
                const float* d = dist.ptr<float>(y);
                for (int x = edge(cx); x < std::min(ink.cols, edge(cx + 1)); ++x) top = std::max(top, d[x]);
            }
            // 0.5 of cells, was 0.8: the 1000 dpi fingertips carried visibly too many pores.
            if (top <= center || rng_.uniform(0.0, 1.0) > 0.5) continue;
            const float near_top = std::max(center, 0.7f * top);
            int seen = 0;
            cv::Point best(-1, -1);
            for (int y = edge(cy); y < std::min(ink.rows, edge(cy + 1)); ++y) {
                const float* d = dist.ptr<float>(y);
                for (int x = edge(cx); x < std::min(ink.cols, edge(cx + 1)); ++x)
                    if (d[x] >= near_top && rng_.uniform(0, ++seen) == 0) best = {x, y};
            }
            if (best.x < 0) continue;
            bool crowded = false;
            const int nb[4][2] = {{-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
            for (const auto& o : nb) {
                const int nx = cx + o[0], ny = cy + o[1];
                if (nx < 0 || ny < 0 || nx >= gx) continue;
                const cv::Point q = placed[static_cast<size_t>(ny) * gx + nx];
                if (q.x >= 0 && std::pow(q.x - best.x, 2) + std::pow(q.y - best.y, 2) < min_gap2) crowded = true;
            }
            if (crowded) continue;
            placed[static_cast<size_t>(cy) * gx + cx] = best;
            ++pores;
            if (region_of(labels_.at<uint8_t>(best)) == DISTAL) ++distal_pores;
            if (radius == 0) {
                ink.at<float>(best) *= 0.15f;
                pores_.at<uint8_t>(best) = 255;
            } else {
                const int r = radius + (rng_.uniform(0, 4) == 0 ? grow : 0);
                cv::circle(ink, best, r, cv::Scalar(0), cv::FILLED, cv::LINE_8);
                cv::circle(pores_, best, r, cv::Scalar(255), cv::FILLED, cv::LINE_8);
            }
        }
    }
    {
        long long distal_px = 0;
        for (int y = 0; y < labels_.rows; ++y) {
            const uint8_t* lab = labels_.ptr<uint8_t>(y);
            const uint8_t* cr = creases_.ptr<uint8_t>(y);
            for (int x = 0; x < labels_.cols; ++x)
                if (lab[x] && region_of(lab[x]) == DISTAL && !cr[x]) ++distal_px;
        }
        const double mm2 = distal_px * std::pow(25.4 / dpi_, 2);
        char buf[120];
        std::snprintf(buf, sizeof(buf), " count=%d distal=%.1f/9mm2", pores, mm2 > 0 ? 9.0 * distal_pores / mm2 : 0.0);
        pore_summary_ = buf;
    }

    ink.convertTo(image_, CV_8U, -235.0, 255.0);

    // Relief for the height map, built from geometry only (not from the ink image, whose
    // grain, blotches and ragged ends are print artefacts). Ridge crest +0.5 and furrow -0.5
    // at full strength; creases are cut to -1 and take the ridges with them; the ridge
    // amplitude, crease depth and pits fade to zero at the hand edge so the outline has no
    // cliff. Ridges differ by region: fingertip pads are the highest with sharp crests, the
    // palm is lower, with rounder crests and a slow undulation of height.
    {
        // Ridge strength per region (art values), blended over ~0.25 cm so the palm areas
        // do not meet in steps.
        static const float kRegionRelief[9] = {0.f, 1.0f, 0.85f, 0.8f, 0.65f, 0.55f, 0.55f, 0.5f, 0.5f};
        cv::Mat strength(labels_.size(), CV_32F, cv::Scalar(0));
        cv::Mat covered(labels_.size(), CV_32F, cv::Scalar(0));
        for (int y = 0; y < labels_.rows; ++y) {
            const uint8_t* lab = labels_.ptr<uint8_t>(y);
            float* sr = strength.ptr<float>(y);
            float* cov = covered.ptr<float>(y);
            for (int x = 0; x < labels_.cols; ++x) {
                if (!lab[x]) continue;
                sr[x] = kRegionRelief[std::clamp(region_of(lab[x]), 0, 8)];
                cov[x] = 1.f;
            }
        }
        const double region_sigma = std::max(1.0, px(0.25));
        cv::GaussianBlur(strength, strength, cv::Size(0, 0), region_sigma);
        cv::GaussianBlur(covered, covered, cv::Size(0, 0), region_sigma);
        strength /= cv::max(covered, 1e-3);

        cv::Mat sharp, soft;
        cv::GaussianBlur(ridges_, sharp, cv::Size(0, 0), 0.15 * base_period_);
        cv::GaussianBlur(ridges_, soft, cv::Size(0, 0), 0.22 * base_period_);

        // Slow variation of palm height: its own random stream, so nothing else shifts.
        cv::RNG relief_rng(stream_seed(5));
        const int cell = std::max(8, cvRound(px(0.5)));
        cv::Mat swell(labels_.rows / cell + 3, labels_.cols / cell + 3, CV_32F), lift(swell.size(), CV_32F);
        relief_rng.fill(swell, cv::RNG::UNIFORM, -1.0, 1.0);
        relief_rng.fill(lift, cv::RNG::UNIFORM, -1.0, 1.0);
        cv::resize(swell, swell, labels_.size(), 0, 0, cv::INTER_CUBIC);
        cv::resize(lift, lift, labels_.size(), 0, 0, cv::INTER_CUBIC);

        // Crease depth from the centre lines: per pixel the nearest segment (distance over the
        // local radius, position along the stroke), then the editor's two profile curves. Distance
        // to the segment, not to the nearest sample, so thin creases stay continuous.
        cv::Mat groove(labels_.size(), CV_32F, cv::Scalar(0));
        {
            const std::vector<float> lut_cross = profile_lut(kCrossPoints, kCrossReach);
            const std::vector<float> lut_along = profile_lut(kAlongPoints, 1.0);
            cv::Mat near_u(labels_.size(), CV_32F, cv::Scalar(1e9)), near_t(labels_.size(), CV_32F, cv::Scalar(0));
            for (const Stroke& stroke : strokes_) {
                const size_t n = stroke.pts.size();
                if (n < 2 || !with_creases_) continue;
                std::vector<double> arc(n, 0.0);
                for (size_t i = 1; i < n; ++i)
                    arc[i] = arc[i - 1] + std::hypot(double(stroke.pts[i].x - stroke.pts[i - 1].x), double(stroke.pts[i].y - stroke.pts[i - 1].y));
                const double total = std::max(1.0, arc.back());
                for (size_t i = 0; i + 1 < n; ++i) {
                    const double ax = stroke.pts[i].x, ay = stroke.pts[i].y, bx = stroke.pts[i + 1].x, by = stroke.pts[i + 1].y;
                    const double ar = std::max(1, stroke.radii[i]), br = std::max(1, stroke.radii[i + 1]);
                    const double vx = bx - ax, vy = by - ay, vv = std::max(1e-9, vx * vx + vy * vy);
                    const int reach = static_cast<int>(std::ceil(std::max(ar, br) * kCrossReach)) + 1;
                    const int xa = std::max(0, static_cast<int>(std::floor(std::min(ax, bx))) - reach);
                    const int xb = std::min(labels_.cols - 1, static_cast<int>(std::ceil(std::max(ax, bx))) + reach);
                    const int ya = std::max(0, static_cast<int>(std::floor(std::min(ay, by))) - reach);
                    const int yb = std::min(labels_.rows - 1, static_cast<int>(std::ceil(std::max(ay, by))) + reach);
                    for (int y = ya; y <= yb; ++y) {
                        float* nu = near_u.ptr<float>(y);
                        float* nt = near_t.ptr<float>(y);
                        for (int x = xa; x <= xb; ++x) {
                            const double s = std::clamp(((x - ax) * vx + (y - ay) * vy) / vv, 0.0, 1.0);
                            const double r = ar + (br - ar) * s;
                            const double d = std::hypot(x - (ax + vx * s), y - (ay + vy * s)) / r;
                            if (d < nu[x]) {
                                nu[x] = static_cast<float>(d);
                                nt[x] = static_cast<float>((arc[i] + (arc[i + 1] - arc[i]) * s) / total);
                            }
                        }
                    }
                }
            }
            for (int y = 0; y < labels_.rows; ++y) {
                const float* nu = near_u.ptr<float>(y);
                const float* nt = near_t.ptr<float>(y);
                float* gr = groove.ptr<float>(y);
                for (int x = 0; x < labels_.cols; ++x) {
                    if (nu[x] >= kCrossReach) continue;
                    const float c = lut_cross[static_cast<int>(nu[x] / kCrossReach * (kProfileLut - 1))];
                    const float a = lut_along[static_cast<int>(std::clamp(nt[x], 0.f, 1.f) * (kProfileLut - 1))];
                    gr[x] = static_cast<float>(kCreaseDepth) * c * a;
                }
            }
        }
        cv::Mat pit;
        pores_.convertTo(pit, CV_32F, 1.0 / 255);
        cv::GaussianBlur(pit, pit, cv::Size(0, 0), 0.7);
        pit = cv::min(pit * 2.0, 1.0);
        height_ = cv::Mat::zeros(labels_.size(), CV_32F);
        const double palm_swell = kPalmSwell, palm_lift = kPalmLift;
        for (int y = 0; y < labels_.rows; ++y) {
            const uchar* h = hand.ptr<uchar>(y);
            const float* sh = sharp.ptr<float>(y);
            const float* so = soft.ptr<float>(y);
            const float* st = strength.ptr<float>(y);
            const float* sw = swell.ptr<float>(y);
            const float* lf = lift.ptr<float>(y);
            const float* g = groove.ptr<float>(y);
            const float* p = pit.ptr<float>(y);
            const float* e = edge_dist.ptr<float>(y);
            float* out = height_.ptr<float>(y);
            for (int x = 0; x < labels_.cols; ++x) {
                if (!h[x]) continue;
                const double amp = smoothstep(e[x] / fade);
                const double w = st[x];
                const double palmness = std::clamp((1.0 - w) / 0.45, 0.0, 1.0);
                const double crest = std::clamp<double>((1.0 - palmness) * sh[x] + palmness * so[x], -1.0, 1.0);
                const double ridge = 0.5 * crest * w * (1.0 + palm_swell * palmness * sw[x]) + palm_lift * palmness * lf[x];
                // Creases that run off the outline fade out with the ridges instead of ending in a cliff.
                const double cut = g[x] * amp;
                double v = amp * (1.0 - std::min(cut, 1.0)) * ridge - cut;
                const double pit_depth = p[x] * amp;
                v = v * (1.0 - pit_depth) - 0.30 * w * pit_depth;
                // Crossing horizontal and vertical lines on the phalanges, over the parallel
                // ridges. Shallow, and faded on the joint itself, where the coarse band and the
                // model's flexion crease are the thick mark.
                const int region = region_of(h[x] ? labels_.at<uint8_t>(y, x) : 0);
                const int finger = finger_of(h[x] ? labels_.at<uint8_t>(y, x) : 0);
                if ((region == MIDDLE || region == PROXIMAL) && finger < kFingers) {
                    const Finger& f = fingers_[finger];
                    const cv::Point2d rel = to_cm(x, y) - f.base;
                    const double along = rel.dot(f.axis_dir);
                    const double across_cm = rel.dot(f.across);
                    const int s0 = region == MIDDLE ? 1 : 0;
                    const double dj = std::min(std::abs(along - f.seg_at[s0]), std::abs(along - f.seg_at[s0 + 1]));
                    auto nearest = [](double t, double spacing, double phase) {
                        double m = std::fmod(t - phase, spacing);
                        if (m < 0) m += spacing;
                        return std::min(m, spacing - m);
                    };
                    // Bend and stretch the grid, and drop pieces of each line, so the crosshatch
                    // is not a ruled lattice. The waves are fixed per finger.
                    const double ax = along + 0.07 * std::sin(across_cm * 8.0 + finger)
                        + 0.04 * std::sin(along * 4.7 + finger * 1.3);
                    const double ay = across_cm + 0.06 * std::sin(along * 6.5 + finger * 0.7)
                        + 0.03 * std::sin(across_cm * 10.0 + finger);
                    const double space_h = 0.34 * (1.0 + 0.35 * std::sin(ax * 3.1 + finger));
                    const double space_v = 0.30 * (1.0 + 0.35 * std::sin(ay * 3.8 + finger * 1.1));
                    const double half_h = 0.060 * (0.7 + 0.5 * (0.5 + 0.5 * std::sin(ay * 9.0 + finger)));
                    const double half_v = 0.055 * (0.7 + 0.5 * (0.5 + 0.5 * std::sin(ax * 8.0 + finger * 1.4)));
                    auto bar = [](double d, double half) {
                        const double u = d / half;
                        if (u >= 1.0) return 0.0;
                        const double t = 1.0 - u;
                        return t * t * (3.0 - 2.0 * t);
                    };
                    const double gap_h = smoothstep((std::sin(ay * 7.0 + ax * 1.5 + finger) - 0.15) / 0.7);
                    const double gap_v = smoothstep((std::sin(ax * 6.2 + ay * 1.2 + finger * 2.0) - 0.15) / 0.7);
                    const double hh = bar(nearest(ax, space_h, finger * 0.13), half_h) * gap_h;
                    const double vv = bar(nearest(ay, space_v, finger * 0.22), half_v) * gap_v;
                    const double cross = std::max(hh, vv) * smoothstep(dj / 0.22);
                    v -= 0.42 * amp * cross;
                }
                out[x] = static_cast<float>(v);
            }
        }
    }

    if (right_hand_) {
        cv::flip(pores_, pores_, 1);
        cv::flip(height_, height_, 1);
        cv::flip(image_, image_, 1);
        cv::flip(labels_, labels_, 1);
        cv::flip(creases_, creases_, 1);
        cv::flip(orientation_, orientation_, 1);
        orientation_ = -orientation_;
        cv::flip(period_, period_, 1);
        cv::flip(ridges_, ridges_, 1);
    }
}

void PalmPrint::generate() {
    std::cout << "palm dpi=" << dpi_ << " seed=" << seed_ << (right_hand_ ? " right" : " left")
              << " population=" << pop_->name << std::endl;
    build_geometry();
    std::cout << "ridge period=" << base_period_ << " px" << std::endl;
    // Pores sit on ridge centres; below about 8 px per ridge (roughly 600 dpi at the default ridge scale) there are too
    // few centre pixels and fingertip pore density drops to about half the real value.
    if (base_period_ < 8)
        std::cout << "note: at " << dpi_ << " dpi pores come out at about half the real density; use -dpi 1000 for pore work" << std::endl;
    rasterize();
    std::cout << "canvas " << labels_.cols << "x" << labels_.rows << std::endl;
    std::cout << "shape" << shape_summary_ << std::endl;
    std::cout << "lines" << line_summary_ << std::endl;
    std::cout << "fingers";
    for (const auto& f : fingers_) std::cout << " " << f.name << "=" << pattern_name(f.pattern);
    std::cout << std::endl;
    std::cout << "palm thenar=" << (thenar_whorl_ ? "whorl" : "arc") << " I2=" << inter_loop_[0]
              << " I3=" << inter_loop_[1] << " I4=" << inter_loop_[2]
              << " hypothenar=" << (hypo_pattern_ == ARCH ? "arch" : "loop") << std::endl;
    build_orientation();
    std::cout << "flow" << guide_summary_ << std::endl;
    build_period();
    render_ridges();
    composite();
    std::cout << "pores" << pore_summary_ << std::endl;
}

bool PalmPrint::save(const std::string& path) const {
    std::filesystem::path file(path);
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path());
    return !image_.empty() && cv::imwrite(path, image_);
}

bool PalmPrint::save_layers(const std::string& directory) const {
    std::filesystem::create_directories(directory);
    const cv::Vec3b palette[] = {
        {0, 0, 0}, {40, 80, 220}, {40, 180, 80}, {200, 160, 40},
        {180, 80, 200}, {60, 140, 220}, {80, 80, 200}, {160, 160, 160}, {120, 80, 40}
    };
    cv::Mat regions(labels_.size(), CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat hsv(labels_.size(), CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat period_u8(labels_.size(), CV_8U, cv::Scalar(0));
    cv::Mat ridge_u8(labels_.size(), CV_8U, cv::Scalar(255));
    for (int y = 0; y < labels_.rows; ++y) {
        const uint8_t* lab = labels_.ptr<uint8_t>(y);
        const float* ang = orientation_.ptr<float>(y);
        const float* per = period_.ptr<float>(y);
        const float* ridge = ridges_.ptr<float>(y);
        cv::Vec3b* reg = regions.ptr<cv::Vec3b>(y);
        cv::Vec3b* hrow = hsv.ptr<cv::Vec3b>(y);
        uchar* prow = period_u8.ptr<uchar>(y);
        uchar* rrow = ridge_u8.ptr<uchar>(y);
        for (int x = 0; x < labels_.cols; ++x) {
            if (!lab[x]) continue;
            reg[x] = palette[std::clamp(region_of(lab[x]), 0, 8)];
            double hue = std::fmod(std::fmod(static_cast<double>(ang[x]), CV_PI) + CV_PI, CV_PI) / CV_PI;
            hrow[x] = cv::Vec3b(static_cast<uchar>(hue * 179), 200, 255);
            double t = (per[x] - period_min_) / std::max(1e-6, period_max_ - period_min_);
            prow[x] = static_cast<uchar>(std::clamp(t, 0.0, 1.0) * 255);
            rrow[x] = static_cast<uchar>(std::clamp(127.5 - 127.5 * ridge[x], 0.0, 255.0));
        }
    }
    cv::Mat orient_bgr;
    cv::cvtColor(hsv, orient_bgr, cv::COLOR_HSV2BGR);
    bool ok = true;
    ok = cv::imwrite(directory + "/regions.png", regions) && ok;
    ok = cv::imwrite(directory + "/orientation.png", orient_bgr) && ok;
    ok = cv::imwrite(directory + "/period.png", period_u8) && ok;
    ok = cv::imwrite(directory + "/ridges.png", ridge_u8) && ok;
    ok = cv::imwrite(directory + "/creases.png", creases_) && ok;
    ok = cv::imwrite(directory + "/palmprint.jpg", image_) && ok;
    return ok;
}

bool PalmPrint::save_height(const std::string& path, double relief_mm) const {
    if (height_.empty()) return false;
    std::filesystem::path file(path);
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path());
    // Relief units -1..+1 map to 0..65535, so flat ground (and everything outside the hand)
    // is mid grey 32768 and 65535 is +relief_mm. The deepest crease is about -0.9 with the
    // current profile; anything deeper than -1 would clip.
    cv::Mat height16;
    height_.convertTo(height16, CV_16U, 32767.5, 32767.5);
    const double mm_px = 25.4 / dpi_;
    std::printf("height %dx%d px, %.2f x %.2f cm, %.3f mm/px; relief %.3f mm crest-to-furrow; 0..65535 = -%.3f..+%.3f mm (flat = 32768)\n",
        height16.cols, height16.rows, height16.cols * mm_px / 10.0, height16.rows * mm_px / 10.0, mm_px,
        relief_mm, relief_mm, relief_mm);
    return cv::imwrite(path, height16);
}

bool PalmPrint::dump_creases(const std::string& path) const {
    if (labels_.empty()) return false;
    std::filesystem::path file(path);
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path());
    std::ofstream out(path);
    if (!out) return false;
    const int full_w = labels_.cols;
    // Strokes are kept in left-hand image coordinates; mirror them for -right so they match the image.
    auto fx = [&](int x) { return right_hand_ ? full_w - 1 - x : x; };

    // Only the palm (plus a little margin) is written, so a 600 dpi dump stays small enough for a
    // browser. Finger joint creases that reach into this window are included.
    int x0 = labels_.cols, y0 = labels_.rows, x1 = -1, y1 = -1;
    for (int y = 0; y < labels_.rows; ++y) {
        const uint8_t* lab = labels_.ptr<uint8_t>(y);
        for (int x = 0; x < labels_.cols; ++x)
            if (lab[x] && finger_of(lab[x]) == kPalm) {
                x0 = std::min(x0, x); x1 = std::max(x1, x);
                y0 = std::min(y0, y); y1 = std::max(y1, y);
            }
    }
    if (x1 < 0) return false;
    const int pad = std::max(2, cvRound(px(0.3)));
    x0 = std::max(0, x0 - pad); y0 = std::max(0, y0 - pad);
    x1 = std::min(labels_.cols - 1, x1 + pad); y1 = std::min(labels_.rows - 1, y1 + pad);
    const int width = x1 - x0 + 1, height = y1 - y0 + 1;

    cv::Mat mask;
    cv::compare(labels_, 0, mask, cv::CMP_GT);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    size_t biggest = 0;
    for (size_t i = 1; i < contours.size(); ++i)
        if (contours[i].size() > contours[biggest].size()) biggest = i;
    std::vector<cv::Point> outline;
    if (!contours.empty()) cv::approxPolyDP(contours[biggest], outline, 1.5, true);

    char buf[128];
    // x0/y0: where the window sits in the full image (labels_ is already mirrored for -right).
    std::snprintf(buf, sizeof(buf), "{\"dpi\":%d,\"width\":%d,\"height\":%d,\"px_per_cm\":%.4f,\"x0\":%d,\"y0\":%d,",
        dpi_, width, height, scale_, x0, y0);
    out << buf << "\"outline\":[";
    for (size_t i = 0; i < outline.size(); ++i) {
        std::snprintf(buf, sizeof(buf), "%s[%d,%d]", i ? "," : "", outline[i].x - x0, outline[i].y - y0);
        out << buf;
    }
    out << "],\"strokes\":[";
    bool first_stroke = true;
    for (const Stroke& stroke : strokes_) {
        if (stroke.pts.size() < 2) continue;
        // Position along the whole stroke (0..1), so cutting the window does not distort it.
        std::vector<double> arc(stroke.pts.size(), 0.0);
        for (size_t i = 1; i < stroke.pts.size(); ++i)
            arc[i] = arc[i - 1] + std::hypot(double(stroke.pts[i].x - stroke.pts[i - 1].x), double(stroke.pts[i].y - stroke.pts[i - 1].y));
        const double total = std::max(1.0, arc.back());
        std::string body;
        auto flush = [&]() {
            if (body.empty()) return;
            out << (first_stroke ? "" : ",") << "{\"ragged\":" << stroke.ragged << ",\"pts\":[" << body << "]}";
            first_stroke = false;
            body.clear();
        };
        // Every other sample is enough to redraw the line (the reader joins them with segments);
        // a stroke that leaves the window and comes back is written as separate pieces.
        for (size_t i = 0; i < stroke.pts.size(); i += 2) {
            const int x = fx(stroke.pts[i].x) - x0, y = stroke.pts[i].y - y0;
            if (x < -8 || y < -8 || x > width + 8 || y > height + 8) { flush(); continue; }
            std::snprintf(buf, sizeof(buf), "%s[%d,%d,%d,%.4f]", body.empty() ? "" : ",", x, y, stroke.radii[i], arc[i] / total);
            body += buf;
        }
        flush();
    }
    out << "]}";
    return static_cast<bool>(out);
}

bool PalmPrint::dump_geometry(const std::string& path) const {
    if (labels_.empty()) return false;
    std::filesystem::path file(path);
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path());
    std::ofstream out(path);
    if (!out) return false;
    // Finger geometry lives in the left-hand frame; labels_ is already mirrored for -right.
    auto pt = [&](const cv::Point2d& cm) {
        const cv::Point2d q = warp(cm);
        double x = (q.x - bounds_.x) * scale_ + margin_, y = (q.y - bounds_.y) * scale_ + margin_;
        if (right_hand_) x = labels_.cols - 1 - x;
        char b[64];
        std::snprintf(b, sizeof(b), "[%.2f,%.2f]", x, y);
        return std::string(b);
    };
    char buf[160];
    std::snprintf(buf, sizeof(buf), "{\"dpi\":%d,\"width\":%d,\"height\":%d,\"px_per_cm\":%.4f,\"right\":%s,\"fingers\":[",
        dpi_, labels_.cols, labels_.rows, scale_, right_hand_ ? "true" : "false");
    out << buf;
    for (int i = 0; i < kFingers; ++i) {
        const Finger& f = fingers_[i];
        auto half_width = [&](double s) { return 0.5 * f.width * (1.0 - 0.14 * std::clamp(s / f.length, 0.0, 1.0)); };
        // Joint boundaries from the base (s = 0) to the end of the distal segment; the region
        // fields change there, so these are the lines a model's flexion creases must cover.
        out << (i ? "," : "") << "{\"name\":\"" << f.name << "\",\"segments\":" << f.segments << ",\"joints\":[";
        for (int s = 0; s <= f.segments; ++s) {
            const cv::Point2d c = f.base + f.axis_dir * f.seg_at[s];
            const double hw = half_width(f.seg_at[s]);
            out << (s ? "," : "") << "{\"along_cm\":" << f.seg_at[s] << ",\"c\":" << pt(c)
                << ",\"a\":" << pt(c + f.across * hw) << ",\"b\":" << pt(c - f.across * hw) << "}";
        }
        // The distal cap is a circle of the end half width around the last joint point.
        out << "],\"tip\":" << pt(f.base + f.axis_dir * (f.length + half_width(f.length))) << "}";
    }
    cv::Mat mask;
    cv::compare(labels_, 0, mask, cv::CMP_GT);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    size_t biggest = 0;
    for (size_t i = 1; i < contours.size(); ++i)
        if (contours[i].size() > contours[biggest].size()) biggest = i;
    out << "],\"outline\":[";
    if (!contours.empty())
        for (size_t i = 0; i < contours[biggest].size(); ++i)
            out << (i ? "," : "") << "[" << contours[biggest][i].x << "," << contours[biggest][i].y << "]";
    out << "]}";
    return static_cast<bool>(out);
}
