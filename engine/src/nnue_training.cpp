// nnue_training.cpp — NNUE TDLeaf(λ) training: FP32 shadow weights, gradient
// accumulation, Adam optimizer, requantization, and .tdleaf.bin I/O.
//
// Unity-build position: after nnue.cpp (needs static weight arrays), before
// tdleaf.cpp.  Only compiled when TDLEAF=1.
// ===========================================================================
#if TDLEAF

#include <random>
#include <cmath>
#include <vector>
#include <sys/file.h>   // flock, LOCK_EX, LOCK_SH, LOCK_UN
#include <fcntl.h>      // open, O_RDONLY, O_RDWR, O_CREAT
#include <unistd.h>     // close
#include "tdleaf.h"
#include "hash.h"   // score_table, SCORE_SIZE, score_rec — for cache invalidation

// ---------------------------------------------------------------------------
// FP32 shadow copies of FC weights (natural output-major layout)
// ---------------------------------------------------------------------------
static float l0_weights_f32[NNUE_LAYER_STACKS][NNUE_L0_SIZE * NNUE_L0_INPUT];
static float l0_biases_f32 [NNUE_LAYER_STACKS][NNUE_L0_SIZE];
static float l1_weights_f32[NNUE_LAYER_STACKS][NNUE_L1_SIZE * NNUE_L1_PADDED];
static float l1_biases_f32 [NNUE_LAYER_STACKS][NNUE_L1_SIZE];
static float l2_weights_f32[NNUE_LAYER_STACKS][NNUE_L2_PADDED];
static float l2_bias_f32   [NNUE_LAYER_STACKS];

// Update counts — per weight/bias, incremented each game a non-zero gradient was applied.
// Saved to / loaded from .tdleaf.bin so training history accumulates across sessions.
static uint32_t l0_weights_cnt[NNUE_LAYER_STACKS][NNUE_L0_SIZE * NNUE_L0_INPUT];
static uint32_t l0_biases_cnt [NNUE_LAYER_STACKS][NNUE_L0_SIZE];
static uint32_t l1_weights_cnt[NNUE_LAYER_STACKS][NNUE_L1_SIZE * NNUE_L1_PADDED];
static uint32_t l1_biases_cnt [NNUE_LAYER_STACKS][NNUE_L1_SIZE];
static uint32_t l2_weights_cnt[NNUE_LAYER_STACKS][NNUE_L2_PADDED];
static uint32_t l2_bias_cnt   [NNUE_LAYER_STACKS];

// Gradient accumulators (zeroed before each apply, filled by
// nnue_accumulate_gradients).  Grouped into NNUEGradBuf so the offline batch
// trainer can give each worker thread a private accumulation target and reduce
// them into the global instance (see the nnue_gradbuf_* helpers below and
// docs/history/BT_PARALLEL_PLAN.md).  The online TDLeaf path always uses g_grad.
struct NNUEGradBuf {
    float grad_l0_w[NNUE_LAYER_STACKS][NNUE_L0_SIZE * NNUE_L0_INPUT];
    float grad_l0_b[NNUE_LAYER_STACKS][NNUE_L0_SIZE];
    float grad_l1_w[NNUE_LAYER_STACKS][NNUE_L1_SIZE * NNUE_L1_PADDED];
    float grad_l1_b[NNUE_LAYER_STACKS][NNUE_L1_SIZE];
    float grad_l2_w[NNUE_LAYER_STACKS][NNUE_L2_PADDED];
    float grad_l2_b[NNUE_LAYER_STACKS];
    float grad_ft_bias[NNUE_HALF_DIMS];
    float *grad_ft_w   = nullptr;  // heap [FT_INPUTS × HALF_DIMS] ~92 MB
    float *grad_psqt_w = nullptr;  // heap [FT_INPUTS × PSQT_BKTS] ~720 KB
    bool  *ft_dirty    = nullptr;  // heap [FT_INPUTS] — feature rows with non-zero grad
    int   *dirty_list  = nullptr;  // heap [FT_INPUTS] — worker buffers: list of dirty
                                   // rows for O(dirty) reduce/clear (nullptr on g_grad,
                                   // whose serial tail full-scans ft_dirty instead)
    int    dirty_n     = 0;        // number of valid entries in dirty_list
};
static NNUEGradBuf g_grad;         // online / reduce-target instance

// Back-compat aliases: the clip/apply/requantize/init code addresses the global
// accumulators by their historical names.  Only nnue_accumulate_gradients is
// parameterized by target buffer (gb->...); every other function operates on
// g_grad, so these aliases keep that code byte-for-byte unchanged.
static float (&grad_l0_w)[NNUE_LAYER_STACKS][NNUE_L0_SIZE * NNUE_L0_INPUT] = g_grad.grad_l0_w;
static float (&grad_l0_b)[NNUE_LAYER_STACKS][NNUE_L0_SIZE]                 = g_grad.grad_l0_b;
static float (&grad_l1_w)[NNUE_LAYER_STACKS][NNUE_L1_SIZE * NNUE_L1_PADDED] = g_grad.grad_l1_w;
static float (&grad_l1_b)[NNUE_LAYER_STACKS][NNUE_L1_SIZE]                 = g_grad.grad_l1_b;
static float (&grad_l2_w)[NNUE_LAYER_STACKS][NNUE_L2_PADDED]               = g_grad.grad_l2_w;
static float (&grad_l2_b)[NNUE_LAYER_STACKS]                               = g_grad.grad_l2_b;

// FT/PSQT float shadow arrays (heap — OS lazy-paged, physical use ∝ active features)
// ft_weights_f32 / grad_ft_w: [FT_INPUTS × HALF_DIMS]  ~92 MB each
// psqt_weights_f32 / grad_psqt_w: [FT_INPUTS × PSQT_BKTS] ~720 KB each
// ft_dirty: [FT_INPUTS] — which feature rows received gradient this game
static float    *ft_weights_f32   = nullptr;
// psqt_weights_f32 forward-declared near top of file (used in nnue_write_nnue)
static uint32_t *ft_weights_cnt   = nullptr;  // update count per FT weight
static uint32_t *psqt_weights_cnt = nullptr;  // update count per PSQT weight
// grad_ft_w / grad_psqt_w / ft_dirty now live in g_grad (see NNUEGradBuf above);
// aliased back to their historical names so the code below is unchanged.
static float    *&grad_ft_w       = g_grad.grad_ft_w;    // FT weight gradients
static float    *&grad_psqt_w     = g_grad.grad_psqt_w;  // PSQT weight gradients
static bool      *&ft_dirty       = g_grad.ft_dirty;     // which feature rows are non-zero

// FT bias float shadow, gradient accumulator, and update count (all NNUE_HALF_DIMS).
// Static (16 KB total) — no heap allocation needed.
static float    ft_biases_f32 [NNUE_HALF_DIMS] = {};
static float    (&grad_ft_bias)[NNUE_HALF_DIMS] = g_grad.grad_ft_bias;  // lives in g_grad
static uint32_t ft_bias_cnt   [NNUE_HALF_DIMS] = {};

// ---------------------------------------------------------------------------
// Adam moment arrays — session-local (process memory only; not saved to .tdleaf.bin).
// All zeroed at session start in nnue_init_fp32_weights / nnue_init_zero_weights.
//
// FC layers + FT biases: true per-weight m and v (static, ~1.1 MB total).
// FT weights:            per-weight v (RMSProp; m omitted — per-dim m would
//                        require 92 MB heap and the per-row mean is too coarse
//                        to be directionally useful).  Heap, ~92 MB (OS lazy-paged).
// PSQT:                  per-weight m and v (heap, ~1.4 MB; only 8 buckets/row
//                        so per-weight is affordable and per-row is too coarse).
// ---------------------------------------------------------------------------
static float v_l0_w[NNUE_LAYER_STACKS][NNUE_L0_SIZE * NNUE_L0_INPUT] = {};
static float v_l0_b[NNUE_LAYER_STACKS][NNUE_L0_SIZE]                  = {};
static float v_l1_w[NNUE_LAYER_STACKS][NNUE_L1_SIZE * NNUE_L1_PADDED] = {};
static float v_l1_b[NNUE_LAYER_STACKS][NNUE_L1_SIZE]                  = {};
static float v_l2_w[NNUE_LAYER_STACKS][NNUE_L2_PADDED]                = {};
static float v_l2_b[NNUE_LAYER_STACKS]                                 = {};
static float v_ft_bias[NNUE_HALF_DIMS]                                  = {};

static float m_l0_w[NNUE_LAYER_STACKS][NNUE_L0_SIZE * NNUE_L0_INPUT] = {};
static float m_l0_b[NNUE_LAYER_STACKS][NNUE_L0_SIZE]                  = {};
static float m_l1_w[NNUE_LAYER_STACKS][NNUE_L1_SIZE * NNUE_L1_PADDED] = {};
static float m_l1_b[NNUE_LAYER_STACKS][NNUE_L1_SIZE]                  = {};
static float m_l2_w[NNUE_LAYER_STACKS][NNUE_L2_PADDED]                = {};
static float m_l2_b[NNUE_LAYER_STACKS]                                 = {};
static float m_ft_bias[NNUE_HALF_DIMS]                                  = {};

// Per-weight count of how many times THIS weight's v_ft_w has been updated
// since it was last zeroed -- i.e. v's own sample count, which is what Adam's
// bias correction needs.  Session-local and NOT persisted: a row whose v came
// back from disk uses the persisted ft_weights_cnt instead (see the update
// loops).  uint16 saturating is ample -- bc2 = 1-beta2^t is 0.999 by t~7000, so
// anything beyond that is indistinguishable from 1.  46 MB.
//
// This must NOT be folded into ft_weights_cnt: that array doubles as the save
// filter (a row is written to the sparse section iff some cnt != 0), so zeroing
// it for cold rows would silently drop previously-trained FT rows from the
// .tdleaf.bin and revert them to their base .nnue values.
static uint16_t *ft_w_vsamples = nullptr;

// bc2_table[t] = 1 - BETA2^t, so the per-weight correction costs a load instead
// of a powf in the innermost loop.  Beyond the table bc2 is 1.0 to float
// precision.
static const int BC2_TABLE_N = 8192;
static float bc2_table[BC2_TABLE_N];
static bool  bc2_table_ready = false;
static void nnue_init_bc2_table()
{
    if (bc2_table_ready) return;
    for (int t = 0; t < BC2_TABLE_N; t++)
        bc2_table[t] = 1.0f - powf(TDLEAF_ADAM_BETA2, (float)t);
    bc2_table[0] = 1.0f;            // never used; avoid a divide-by-zero if it is
    bc2_table_ready = true;
}
static inline float nnue_bc2(uint32_t t)
{
    return (t < (uint32_t)BC2_TABLE_N) ? bc2_table[t] : 1.0f;
}

static float    *v_ft_w    = nullptr;  // [NNUE_FT_INPUTS × NNUE_HALF_DIMS] — FT per-weight second moment (~92 MB, OS lazy-paged)
static bool     *ft_v_warmed = nullptr; // [NNUE_FT_INPUTS] — true if v_ft_w row was loaded from disk (v8+).
                                        // Warmed rows use t_adam for bc2; fresh rows use min(t_adam,t_ft_session).
static float    *v_psqt_w  = nullptr;  // [NNUE_FT_INPUTS × PSQT_BKTS] — PSQT per-weight v (~720 KB)
static float    *m_psqt_w  = nullptr;  // [NNUE_FT_INPUTS × PSQT_BKTS] — PSQT per-weight m (~720 KB)

// Global Adam step counter — persisted in .tdleaf.bin so warmup and FC/PSQT
// bias correction survive session restarts.
static uint32_t  t_adam    = 0;

// FT/PSQT feature rows updated by the most recent nnue_apply_gradients call.
// nnue_requantize_fc_applied() re-quantizes only these rows (plus the small FC
// layers) instead of the full 22,528-row FT array — the batch trainer's serial
// tail was otherwise dominated by a full O(23M-weight) requantize every batch.
// Untouched rows keep an int16 value that already matches their FP32 shadow, so
// the targeted requantize is bit-identical to the full one.
static std::vector<int> g_applied_ft_rows;

// ---------------------------------------------------------------------------
// Adam step-clip telemetry — one line to stderr per batch, reset after log.
// Tracks the max unit-less Adam step magnitude (|m_hat/sqrt(v_hat)| or, for
// RMSProp FT, |g/sqrt(v_hat)|) and the number of parameters whose step was
// clipped to TDLEAF_ADAM_STEP_CLIP.  Written as a single fprintf so
// concurrent engines sharing a 2>> log produce intact lines.
// ---------------------------------------------------------------------------
static float step_max_fc      = 0.0f;
static float step_max_ft      = 0.0f;
static float step_max_ft_bias = 0.0f;
static float step_max_psqt    = 0.0f;
static uint64_t step_clips_fc      = 0;
static uint64_t step_clips_ft      = 0;
static double   step_sum_ft        = 0.0;  // sum of |step| over FT weight updates
static uint64_t step_n_ft          = 0;    // count of FT weight updates (for the mean)
static uint64_t step_clips_ft_bias = 0;
static uint64_t step_clips_psqt    = 0;

// Clip the unit-less Adam step and update the per-category max / clip-count.
// Returns the (possibly scaled-down) step.  Symmetric about zero.
static inline float clip_adam_step(float step, float &max_track, uint64_t &clip_count)
{
    float a = fabsf(step);
    if (a > max_track) max_track = a;
    if (a > TDLEAF_ADAM_STEP_CLIP) {
        clip_count++;
        return (step > 0.0f ? TDLEAF_ADAM_STEP_CLIP : -TDLEAF_ADAM_STEP_CLIP);
    }
    return step;
}

// bc1 (beta1=0.9) is skipped only once negligible — see BC1_SKIP_AFTER below.
// bc2 (beta2=0.999) is ALWAYS applied (0.999^20 ~ 0.98 -> bc2 = 0.02; skipping it
// would give ~7x oversized steps).  The unit-less step m_hat/sqrt(v_hat) is
// clipped to TDLEAF_ADAM_STEP_CLIP before the LR multiply.
//
// Session-local FT step counter — intentionally NOT persisted.  v_ft_w is zeroed
// at every startup (too large to persist), so bc2 must be computed relative to the
// current session's step count, not the global t_adam.  Using min(t_adam, t_ft_session)
// for ft_bc2 gives the standard Adam bias-correction formula (v / (1-β²^T)) for
// the freshly-zeroed v, preventing 31×-oversized FT steps on the first batch.
static uint32_t  t_ft_session = 0;

// Session-local step counter for ALL categories, and the flag that says the
// persisted Adam moments were discarded at session start (--opt-reset).
//
// Why this exists: m/v are shared between the ONLINE TDLeaf objective and the
// OFFLINE batch trainer, and the two run at very different accumulated-gradient
// scales (measured 0.039 offline vs 0.168 online — partly a 512-vs-1203
// positions-per-step difference, partly a real per-sample difference).  Adam is
// scale-invariant only in steady state; across a phase boundary the stale v
// makes the first ~1/(1-beta2) = 1000 steps oversized by the scale ratio — at
// TDLEAF_BATCH_SIZE games per step, 1000 x B games of oversized updates.  The
// damage scales with the LR and not with run length, which is the front-loaded,
// LR-proportional loss measured in
// docs/history/Online_Learning_Investigation.md 7.10.
//
// TDLEAF_ADAM_WARMUP does not cover this on an ESTABLISHED net: it keys on the
// PERSISTED t_adam, which by mid-chain is in the millions, so warmup_factor is
// hard 1.0 and only t_ft_session protected the FT weights.  It DOES fire on a
// fresh --init-nnue net (t_adam = 0) — which is why the FT ramp must yield to it
// there, see the double-ramp guard in nnue_apply_gradients.
static uint32_t  t_session = 0;
static bool      opt_cold  = false;

// See nnue.h.  Set from --grad-norm (learner) / --bt-grad-norm (batch trainer).
bool nnue_grad_normalize = false;

// Warmup step count: after --opt-reset the moments are cold and Adam needs
// ~1/(1-beta2) steps to build a usable per-weight v, so the ramp must run on
// THIS session's clock.  Otherwise keep the historical meaning (persisted
// t_adam, i.e. fires only on a brand-new net).
static inline uint32_t nnue_warm_t() { return opt_cold ? t_session : t_adam; }

// Full per-weight Adam step (bias-corrected), returns the LR-scaled update dw.
// Shared by FC weights/biases, FC2, PSQT, and FT biases — only the LR and the
// telemetry accumulators differ.  Was three identical `do_step*` lambdas inside
// nnue_apply_gradients; hoisted to a free function so the per-stack / per-row
// apply bodies can be shared between the serial and parallel apply paths.
static inline float nnue_adam_step(float g, float &m, float &v, uint32_t cnt,
                                   float lr, float &smax, uint64_t &sclip)
{
    m = TDLEAF_ADAM_BETA1 * m + (1.0f - TDLEAF_ADAM_BETA1) * g;
    v = TDLEAF_ADAM_BETA2 * v + (1.0f - TDLEAF_ADAM_BETA2) * g * g;
    // After --opt-reset the moments are freshly zeroed, so bias correction must
    // track THIS session's step count, not the persisted per-weight count --
    // otherwise bc2 ~ 1 against a near-zero v and the first step is ~3x
    // oversized.  Same reasoning as the cold-row FT path above.
    if (opt_cold && cnt > t_session) cnt = t_session;
    uint32_t eff_t = cnt + 1;
    // Skip the first-moment bias correction only once it is genuinely
    // negligible.  With BETA1 = 0.9 the correction factor 1/(1-B1^t) is still
    // 1.138 at t=20 (a 12% understated step) and 1.044 at t=30; it reaches
    // 1.002 at t=60.  Counts are PER WEIGHT, so a threshold that is too low
    // biases every weight during its own updates 20..50 — which for rarely
    // touched PSQT / FT rows can be late in a run, not just at startup.
    const uint32_t BC1_SKIP_AFTER = 60;
    float m_hat = (eff_t >= BC1_SKIP_AFTER) ? m
        : m / (1.0f - powf(TDLEAF_ADAM_BETA1, (float)eff_t));
    float v_hat = v / (1.0f - powf(TDLEAF_ADAM_BETA2, (float)eff_t));
    float step  = m_hat / (sqrtf(v_hat) + TDLEAF_ADAM_EPS);
    step = clip_adam_step(step, smax, sclip);
    return lr * step;
}

// Per-step LR constants + FT bias-corrections, computed once per apply and
// passed to the per-stack / per-row helpers (below) so the batch trainer can
// parallelize apply across the 8 FC stacks and the FT row space.
struct NNUEApplyParams {
    float fc_lr, fc1_lr, fc2_lr, fc_bias_lr, ft_lr, ft_bias_lr, psqt_lr;
    float ft_bc2_cold, ft_bc2_warm;
};

// ---------------------------------------------------------------------------
// nnue_init_zero_weights — fresh-start FC/FT initialisation + classical PSQT
//
// === Design philosophy: start quiet, let TDLeaf build structure from signal ===
// Initial NNUE positional output should be near zero so that classical material
// dominates early play (reasonable game quality).  The network gradually grows
// its influence as TDLeaf learns real patterns from self-play.
//
// === Weight means: all zero ===
// Non-zero means inherited from a trained network (Stockfish 15.1) are the
// endpoint of a fully-converged training run, not a useful prior for TDLeaf.
// Zero mean (the core He/Kaiming principle) is the correct starting point.
//
// === FT weights: std calibrated for healthy CReLU/SqrCReLU activation ===
// ~30 features active per position.  Accumulator = sum of ~30 rows, so
// acc std ≈ √30 × σ.  CReLU divides by 64 (>>6 shift), so the accumulator
// needs values in [0, ~8128] for non-zero CReLU output, and |acc| > 724
// for non-zero SqrCReLU output.  With σ=44, acc std ≈ 241, giving ~40%
// non-zero CReLU activations with mean ~3 — rich input for FC0 learning.
// Too-small σ (e.g. 5) kills >99% of activations, causing mode collapse.
//
// === FC weights: calibrated for signal to survive the /64 CReLU cascade ===
// Each CReLU layer divides by 64 (>>6 shift).  FC0 raw must be large enough
// that FC0_CReLU = FC0_raw/64 gives useful FC1 inputs, otherwise the multi-
// layer FC chain (FC0→FC1→FC2) is dormant and only the passthrough carries
// signal.  With σ=4 and ~400 active CReLU inputs of mean ~3:
//   FC0 raw std ≈ √400 × 3 × 4 ≈ 240, CReLU ≈ 3.8 — healthy FC1 input.
//   fwdOut std ≈ 240 × 1.18 ≈ 283 internal ≈ 5 cp — still quiet.
// FC1 (fan-in 30): σ=3, moderate — FC1 CReLU ≈ 0.5, FC2 sees useful input.
// FC2 (fan-in 32, output): σ=2, positional ≈ 5 cp — quiet enough.
//
// === PSQT ===
// Initialised with pure classical material values (no piece-square bonuses).
// The material term already provides a strong prior; TDLeaf learns positional
// adjustments on top.  Each of the 8 buckets receives the same material value.
//
// === Rejection sampling ===
// Int8 weights use truncated-Gaussian rejection sampling (discard and redraw
// if |w| > 127) rather than clipping, to avoid density spikes at the int8
// boundaries.  With the current stds the rejection rate is negligible.
//
// Both ft_weights (int16, inference) and ft_weights_f32 (float, backprop)
// are initialised together; nnue_apply_gradients keeps them in sync for
// dirty feature rows.
// ---------------------------------------------------------------------------
#define INIT_FT_W_STD     44.0f     // acc std ≈ √30 × 44 ≈ 241; ~40% CReLU active
#define INIT_FC0_W_STD    4.0f      // FC0 CReLU ≈ 3.8; keeps FC1→FC2 chain active
#define INIT_FC1_W_STD    3.0f      // moderate — fan-in 30, low saturation risk
#define INIT_FC2_W_STD    2.0f      // small — keep initial positional output ≈ 0 cp

// Map NNUE PSQT bucket (0..7, selected by piece_count) to a classical gstage
// (0..15, used to index piece_sq[stage][piece][sq]).  Smooth gstage ladder so
// the gstage interpolation gives a continuous PSQT shape across buckets.
//   bucket 0 (1-4 pieces, deep endgame)     → gstage 15
//   bucket 1 (5-8 pieces, late endgame)     → gstage 14
//   bucket 2 (9-12 pieces, early endgame)   → gstage 12
//   bucket 3 (13-16 pieces, late midgame)   → gstage 10
//   bucket 4 (17-20 pieces, midgame)        → gstage  8
//   bucket 5 (21-24 pieces, early midgame)  → gstage  6
//   bucket 6 (25-28 pieces, opening trans.) → gstage  3
//   bucket 7 (29-32 pieces, opening)        → gstage  0
static const int NNUE_BUCKET_TO_GSTAGE[NNUE_PSQT_BKTS] = { 15, 14, 12, 10, 8, 6, 3, 0 };

// Classical PSQT lookup with gstage interpolation, matching score.cpp:380.
//   sq: square index in "black-POV" layout (matches piece_sq[] table layout).
//       For NNUE persp-relative square Y: use Y for enemy-side (black-equivalent),
//       use Y^56 for own-side (white-equivalent, via whitef[] convention).
//   ptype: 1..5 (PAWN..QUEEN); KING (6) returns 0 here — king positional
//          contribution is captured implicitly by the HalfKAv2_hm king bucket.
static inline float classical_pst_cp(int gstage, int ptype, int sq)
{
    if (ptype < 1 || ptype > 5) return 0.f;
    if (gstage >= 12)
        return (float)piece_sq[3][ptype][sq];
    int stage = gstage / 4;
    int rem   = gstage % 4;
    return ((4 - rem) * (float)piece_sq[stage][ptype][sq]
            + rem    * (float)piece_sq[stage + 1][ptype][sq]) / 4.0f;
}

void nnue_init_zero_weights(int prior_mode)
{
    const bool noprior   = (prior_mode == NNUE_PRIOR_NOPRIOR);
    const bool classical = (prior_mode == NNUE_PRIOR_CLASSICAL);
    // ---- FC layers: zero-mean weights (He principle); FC0 std He-adjusted; biases zero ----
    std::mt19937 rng(42);  // fixed seed for reproducibility
    // Truncated normal for int8 weights: reject samples outside [-127, 127]
    // rather than clipping, to avoid artificial density spikes at the boundaries.
    auto rnd_w = [&](float std) -> float {
        std::normal_distribution<float> d(0.0f, std);
        float v;
        do { v = d(rng); } while (v < -127.f || v > 127.f);
        return v;
    };

    for (int s = 0; s < NNUE_LAYER_STACKS; s++) {
        for (int i = 0; i < NNUE_L0_SIZE * NNUE_L0_INPUT; i++)
            l0_weights_f32[s][i] = rnd_w(INIT_FC0_W_STD);
        // Zero the passthrough row (output NNUE_L0_DIRECT): fc0_raw[L0_DIRECT] feeds
        // directly to the final score as fwdOut = fc0_raw[15] * 9600/8128.  With random
        // weights this creates ~81 cp score noise at init (std 4 × √1024 inputs ×
        // SqrCReLU mean ≈ 20 → fc0_raw std ≈ 4 000; scaled: ≈ 81 cp), overwhelming the
        // 100 cp/pawn PSQT material signal and preventing material-aware play from game 1.
        // Starting at zero eliminates this noise; gradient still flows through the
        // passthrough (g_fc0_raw[15] += g_pos × 9600/8128) so it learns normally.
        for (int i = 0; i < NNUE_L0_INPUT; i++)
            l0_weights_f32[s][NNUE_L0_DIRECT * NNUE_L0_INPUT + i] = 0.0f;
        for (int i = 0; i < NNUE_L0_SIZE; i++)
            l0_biases_f32[s][i]  = 0.0f;
        for (int i = 0; i < NNUE_L1_SIZE * NNUE_L1_PADDED; i++)
            l1_weights_f32[s][i] = rnd_w(INIT_FC1_W_STD);
        for (int i = 0; i < NNUE_L1_SIZE; i++)
            l1_biases_f32[s][i]  = 0.0f;
        for (int i = 0; i < NNUE_L2_PADDED; i++)
            l2_weights_f32[s][i] = rnd_w(INIT_FC2_W_STD);
        l2_bias_f32[s] = 0.0f;
    }
    memset(l0_weights_cnt, 0, sizeof(l0_weights_cnt));
    memset(l0_biases_cnt,  0, sizeof(l0_biases_cnt));
    memset(l1_weights_cnt, 0, sizeof(l1_weights_cnt));
    memset(l1_biases_cnt,  0, sizeof(l1_biases_cnt));
    memset(l2_weights_cnt, 0, sizeof(l2_weights_cnt));
    memset(l2_bias_cnt,    0, sizeof(l2_bias_cnt));
    memset(grad_l0_w, 0, sizeof(grad_l0_w));
    memset(grad_l0_b, 0, sizeof(grad_l0_b));
    memset(grad_l1_w, 0, sizeof(grad_l1_w));
    memset(grad_l1_b, 0, sizeof(grad_l1_b));
    memset(grad_l2_w, 0, sizeof(grad_l2_w));
    memset(grad_l2_b, 0, sizeof(grad_l2_b));

    // Adam moment arrays — session-local, reset to zero for fresh network.
    memset(v_l0_w,    0, sizeof(v_l0_w));
    memset(v_l0_b,    0, sizeof(v_l0_b));
    memset(v_l1_w,    0, sizeof(v_l1_w));
    memset(v_l1_b,    0, sizeof(v_l1_b));
    memset(v_l2_w,    0, sizeof(v_l2_w));
    memset(v_l2_b,    0, sizeof(v_l2_b));
    memset(v_ft_bias, 0, sizeof(v_ft_bias));
    memset(m_l0_w,    0, sizeof(m_l0_w));
    memset(m_l0_b,    0, sizeof(m_l0_b));
    memset(m_l1_w,    0, sizeof(m_l1_w));
    memset(m_l1_b,    0, sizeof(m_l1_b));
    memset(m_l2_w,    0, sizeof(m_l2_w));
    memset(m_l2_b,    0, sizeof(m_l2_b));
    memset(m_ft_bias, 0, sizeof(m_ft_bias));
    t_adam = 0;
    if (ft_v_warmed) memset(ft_v_warmed, 0, NNUE_FT_INPUTS * sizeof(bool));

    // ---- FT biases: zero init ----
    // FT weights already break symmetry across dimensions, so zero FT biases
    // are sufficient to get varied SqrCReLU activations from game 1.
    // ft_biases_f32 must also be explicitly zeroed here: nnue_init_fp32_weights()
    // (called just before this) copies ft_biases → ft_biases_f32, but ft_biases
    // was only just allocated (uninitialized memory) when called from --init-nnue
    // mode.  Without this zero, the initial nnue_save_fc_weights() call saves
    // garbage values as FT biases, corrupting every subsequent training session.
    if (ft_biases)
        memset(ft_biases, 0, NNUE_HALF_DIMS * sizeof(int16_t));
    memset(ft_biases_f32, 0, NNUE_HALF_DIMS * sizeof(float));

    // ---- FT weights: random; PSQT: classical material (if !noprior), else zero ----
    // PSQT provides the base material signal.  Despite sigmoid saturation for large
    // material advantages (sigmoid(1200/290) ≈ 0.984), PSQT recovers from corrosive
    // gradients because its 180,224 parameters are updated HETEROGENEOUSLY and SPARSELY:
    // each (king_sq, piece_sq) feature row is updated only when that exact configuration
    // appears in a leaf position.  Different features erode at different rates; positional
    // features (piece activity, king safety) can receive constructive gradient even while
    // material features erode.  A partial material signal persists until FC/FT learns
    // enough chess to provide recovery (~7000 games).
    //
    // Under pure-PSQT the bucketed PSQT is the ONLY material channel; there is no
    // dense piece_val to invert, so material is as robust as the sparse-but-many
    // PSQT feature rows above.
    //
    // PSQT scale: own-piece features set to 2 × cp × 5776/100 so that
    //   (psqt_diff / 2) × 100/5776 = cp contribution to the score.
    // Enemy-piece features stay at zero: psqt_diff = own_val − 0 = own_val, giving the
    // correct one-sided material contribution without double-counting.
    //
    // noprior: PSQT = uniform 100 cp per piece type (P=N=B=R=Q=100).
    // Materially blind from move 1 but value[PAWN] stays at 100 cp, preserving
    // SEE/material-accounting semantics; N/B/R/Q differentiate from 100 cp via
    // PSQT updates during training.
    if (ft_weights_f32) {
        size_t ft_sz   = (size_t)NNUE_FT_INPUTS * NNUE_HALF_DIMS;
        size_t psqt_sz = (size_t)NNUE_FT_INPUTS * NNUE_PSQT_BKTS;
        {
            std::normal_distribution<float> ft_w_dist(0.0f, INIT_FT_W_STD);
            for (size_t i = 0; i < ft_sz; i++) {
                float v = ft_w_dist(rng);
                if (v < -32767.f) v = -32767.f;
                if (v >  32767.f) v =  32767.f;
                ft_weights_f32[i] = v;
                ft_weights[i]     = (int16_t)v;
            }
        }
        // PSQT init: symmetric — own-piece features = +V, enemy-piece features = -V.
        // V = cp × 5776/100 so that psqt_diff contribution of one own piece is:
        //   psqt[stm] += +V, psqt[opp] += -V  →  psqt_diff = 2V
        //   score = psqt_diff/2 × 100/5776 = V × 100/5776 = cp  ✓
        // Both signs required: own positive (piece good for me), enemy negative (piece bad for me).
        // Feature layout within each king-bucket (PS_NB=704 entries per bucket):
        //   ps_slot = (fi % PS_NB) / 128 → 0=pawn, 1=knight, 2=bishop, 3=rook, 4=queen, 5=king
        //   is_own  = (fi % PS_NB) % 128 < 64  (own-piece squares are [0,63], enemy are [64,127])
        // Per-piece-type baseline PSQT (cp).  MATERIAL/CLASSICAL use classical
        // values; CLASSICAL additionally adds the 4-stage piece-square table.
        // NOPRIOR uses uniform 100 cp across all pieces: a minimal material
        // prior that anchors value[PAWN] = value[N] = value[B] = value[R]
        // = value[Q] = 100 cp from the start.  This preserves the SEE /
        // material-accounting semantics that consume value[PAWN] as cp.
        // N/B/R/Q differentiate via PSQT updates during training; the engine is
        // materially blind from move 1 but never sees value[PAWN] clamp to 1.
        static const float MATERIAL_CP_NORMAL[6] = {
            100.f, 380.f, 400.f, 600.f, 1200.f, 0.f,
        };
        static const float MATERIAL_CP_NOPRIOR[6] = {
            100.f, 100.f, 100.f, 100.f, 100.f, 0.f,
        };
        const float *MATERIAL_CP = noprior ? MATERIAL_CP_NOPRIOR : MATERIAL_CP_NORMAL;
        const float SCALE = 5776.f / 100.f;  // cp → PSQT-int32 units

        // Classical PST mean-centering: classical piece-square tables have
        // non-zero mean across the 64 squares (e.g. pawns favour the centre,
        // knights penalise edges).  We pre-compute the per-(slot, bucket) PST
        // mean and subtract it, so each piece type's init material level is
        // exactly MATERIAL_CP[slot] and the PST contributes zero-mean positional
        // deviation only.  (Retained for init reproducibility with the pure-PSQT
        // reference nets; the old slot-mean recenter that consumed this is gone.)
        float pst_mean[5][NNUE_PSQT_BKTS] = {};
        if (classical) {
            for (int slot = 0; slot < 5; slot++) {
                for (int b = 0; b < NNUE_PSQT_BKTS; b++) {
                    double s = 0.0;
                    for (int sq = 0; sq < 64; sq++)
                        s += classical_pst_cp(NNUE_BUCKET_TO_GSTAGE[b],
                                              slot + 1, sq);
                    pst_mean[slot][b] = (float)(s / 64.0);
                }
            }
        }

        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
            int fi_in_bkt = fi % PS_NB;
            int ps_slot   = fi_in_bkt / 128;
            bool is_own   = (fi_in_bkt % 128) < 64;
            int  persp_sq = (fi_in_bkt % 128) & 63;
            // sq_lookup is in piece_sq[] table coordinates.  Table is indexed
            // "from black's POV"; classical does pst[whitef[sq]] for white pieces
            // and pst[sq] for black.  In NNUE persp-relative coords:
            //   own piece at persp_sq Y → equivalent to white piece at real Y
            //     (white-persp: no flip; black-persp: real sq = Y^56, then
            //      whitef[Y^56] = Y — both reduce to table-index Y^56).
            //   enemy piece at persp_sq Y → equivalent to black piece at real Y
            //     (table-index Y, no flip).
            int sq_lookup = is_own ? (persp_sq ^ 56) : persp_sq;
            float   *fp = psqt_weights_f32 + (size_t)fi * NNUE_PSQT_BKTS;
            int32_t *ip = psqt_weights     + (size_t)fi * NNUE_PSQT_BKTS;
            for (int b = 0; b < NNUE_PSQT_BKTS; b++) {
                float pst_cp = 0.f;
                if (classical && ps_slot < 5)
                    pst_cp = classical_pst_cp(NNUE_BUCKET_TO_GSTAGE[b],
                                              ps_slot + 1, sq_lookup)
                           - pst_mean[ps_slot][b];
                float cp  = MATERIAL_CP[ps_slot] + pst_cp;
                float val = (is_own ? +1.f : -1.f) * cp * SCALE;
                fp[b] = val;
                ip[b] = (int32_t)roundf(val);
            }
        }
        memset(ft_weights_cnt,   0, ft_sz   * sizeof(uint32_t));
        memset(psqt_weights_cnt, 0, psqt_sz * sizeof(uint32_t));
        memset(grad_ft_w,        0, ft_sz   * sizeof(float));
        memset(grad_psqt_w,      0, psqt_sz * sizeof(float));
        memset(ft_dirty,         0, NNUE_FT_INPUTS * sizeof(bool));

        // Adam heap arrays — allocate on first use; zero for fresh network.
        if (!v_ft_w)    v_ft_w    = new float[ft_sz]();
        if (!ft_w_vsamples) ft_w_vsamples = new uint16_t[ft_sz]();
        nnue_init_bc2_table();
        if (!v_psqt_w)  v_psqt_w  = new float[psqt_sz]();
        if (!m_psqt_w)  m_psqt_w  = new float[psqt_sz]();
        memset(v_ft_w,    0, ft_sz   * sizeof(float));
        if (ft_w_vsamples) memset(ft_w_vsamples, 0, ft_sz * sizeof(uint16_t));
        memset(v_psqt_w,  0, psqt_sz * sizeof(float));
        memset(m_psqt_w,  0, psqt_sz * sizeof(float));
    }

    // Sync all int8/int16/int32 inference arrays from the zeroed float shadows.
    nnue_requantize_fc();

    // Fingerprint the fresh FT weights so the companion .tdleaf.bin (written
    // immediately after --init-nnue) carries the matching content hash.
    nnue_update_content_hash();

    nnue_zero_initialized = true;
    nnue_init_prior_mode  = prior_mode;

    const char *psqt_desc;
    if (noprior)         psqt_desc = "symmetric uniform 100 cp "
                                     "(own=+V,enemy=-V; P=N=B=R=Q=100 cp) (noprior)";
    else if (classical)  psqt_desc = "classical material + 4-stage piece-square tables "
                                     "(gstage-interpolated across 8 buckets; "
                                     "P=100 N=380 B=400 R=600 Q=1200 cp + pst)";
    else                 psqt_desc = "symmetric classical material "
                                     "(own=+V,enemy=-V; P=100 N=380 B=400 R=600 Q=1200 cp)";
    printf("NNUE TDLeaf: FC weights=N(0,{%.0f,%.0f,%.0f}) passthrough[15]=0; "
           "FT weights=N(0,%.0f); biases=zero; "
           "PSQT=%s (sole material channel)\n",
           INIT_FC0_W_STD, INIT_FC1_W_STD, INIT_FC2_W_STD, INIT_FT_W_STD,
           psqt_desc);
}

// ---------------------------------------------------------------------------
// nnue_init_fp32_weights — dequantize int8 → float after nnue_load()
// ---------------------------------------------------------------------------
void nnue_init_fp32_weights()
{
    // Store weights at raw int8/int32 scale (no q_scale division).
    // The float forward pass uses the same arithmetic as the int path:
    //   fc_raw = bias_int32 + sum(w_int8 * input_[0,127])
    //   activation = clamp(fc_raw / 64, 0, 127)   (CReLU / SqrCReLU)
    // Requantisation is then just round(clamp(w_f32, -127, 127)).
    for (int s = 0; s < NNUE_LAYER_STACKS; s++) {
        // FC0: vdotq layout → natural [o * L0_INPUT + i]
        for (int o = 0; o < NNUE_L0_SIZE; o++) {
            int ob = o / 4, k = o % 4;
            l0_biases_f32[s][o] = (float)l0_biases[s][o];
            for (int i = 0; i < NNUE_L0_INPUT; i++) {
                int ib = i / 4, j = i % 4;
                l0_weights_f32[s][o * NNUE_L0_INPUT + i] =
                    (float)l0_weights[s][ib * 64 + ob * 16 + k * 4 + j];
            }
        }
        // FC1: vdotq layout → natural [o * PADDED + i]
        for (int o = 0; o < NNUE_L1_SIZE; o++) {
            int ob = o / 4, k = o % 4;
            l1_biases_f32[s][o] = (float)l1_biases[s][o];
            for (int i = 0; i < NNUE_L1_PADDED; i++) {
                int ib = i / 4, j = i % 4;
                l1_weights_f32[s][o * NNUE_L1_PADDED + i] =
                    (float)l1_weights[s][ib * 128 + ob * 16 + k * 4 + j];
            }
        }
        // FC2: natural layout (32 weights, 1 output)
        l2_bias_f32[s] = (float)out_biases[s];
        for (int i = 0; i < NNUE_L2_PADDED; i++)
            l2_weights_f32[s][i] = (float)out_weights[s][i];
    }
    memset(l0_weights_cnt, 0, sizeof(l0_weights_cnt));
    memset(l0_biases_cnt,  0, sizeof(l0_biases_cnt));
    memset(l1_weights_cnt, 0, sizeof(l1_weights_cnt));
    memset(l1_biases_cnt,  0, sizeof(l1_biases_cnt));
    memset(l2_weights_cnt, 0, sizeof(l2_weights_cnt));
    memset(l2_bias_cnt,    0, sizeof(l2_bias_cnt));
    memset(grad_l0_w, 0, sizeof(grad_l0_w));
    memset(grad_l0_b, 0, sizeof(grad_l0_b));
    memset(grad_l1_w, 0, sizeof(grad_l1_w));
    memset(grad_l1_b, 0, sizeof(grad_l1_b));
    memset(grad_l2_w, 0, sizeof(grad_l2_w));
    memset(grad_l2_b, 0, sizeof(grad_l2_b));

    // FT/PSQT float shadows — heap allocated; OS lazy-pages them.
    size_t ft_sz   = (size_t)NNUE_FT_INPUTS * NNUE_HALF_DIMS;
    size_t psqt_sz = (size_t)NNUE_FT_INPUTS * NNUE_PSQT_BKTS;
    if (!ft_weights_f32) {
        ft_weights_f32   = new float   [ft_sz];
        psqt_weights_f32 = new float   [psqt_sz];
        ft_weights_cnt   = new uint32_t[ft_sz];
        psqt_weights_cnt = new uint32_t[psqt_sz];
        grad_ft_w        = new float   [ft_sz];
        grad_psqt_w      = new float   [psqt_sz];
        ft_dirty         = new bool    [NNUE_FT_INPUTS];
        // Adam heap arrays — session-local moment arrays for FT and PSQT.
        ft_v_warmed = new bool[NNUE_FT_INPUTS](); // zero-init: no rows warmed yet
        v_ft_w    = new float[ft_sz]();    // per-weight FT second moment (~92 MB, OS lazy-paged)
        ft_w_vsamples = new uint16_t[ft_sz]();  // v's per-weight sample count (~46 MB)
        nnue_init_bc2_table();
        v_psqt_w  = new float[psqt_sz]();
        m_psqt_w  = new float[psqt_sz]();
    }
    // Initialize float shadows from the loaded int16/int32 arrays.
    for (size_t i = 0; i < ft_sz;   i++) ft_weights_f32[i]   = (float)ft_weights[i];
    for (size_t i = 0; i < psqt_sz; i++) psqt_weights_f32[i] = (float)psqt_weights[i];
    memset(ft_weights_cnt,   0, ft_sz   * sizeof(uint32_t));
    memset(psqt_weights_cnt, 0, psqt_sz * sizeof(uint32_t));
    memset(grad_ft_w,        0, ft_sz   * sizeof(float));
    memset(grad_psqt_w,      0, psqt_sz * sizeof(float));
    memset(ft_dirty,         0, NNUE_FT_INPUTS * sizeof(bool));
    memset(ft_v_warmed,      0, NNUE_FT_INPUTS * sizeof(bool));

    // FT bias float shadow: initialise from the loaded int16 array.
    for (int d = 0; d < NNUE_HALF_DIMS; d++) ft_biases_f32[d] = (float)ft_biases[d];
    memset(grad_ft_bias,  0, sizeof(grad_ft_bias));
    memset(ft_bias_cnt,   0, sizeof(ft_bias_cnt));

    // Adam moment arrays — session-local, reset at each session start.
    memset(v_l0_w,    0, sizeof(v_l0_w));
    memset(v_l0_b,    0, sizeof(v_l0_b));
    memset(v_l1_w,    0, sizeof(v_l1_w));
    memset(v_l1_b,    0, sizeof(v_l1_b));
    memset(v_l2_w,    0, sizeof(v_l2_w));
    memset(v_l2_b,    0, sizeof(v_l2_b));
    memset(v_ft_bias, 0, sizeof(v_ft_bias));
    memset(m_l0_w,    0, sizeof(m_l0_w));
    memset(m_l0_b,    0, sizeof(m_l0_b));
    memset(m_l1_w,    0, sizeof(m_l1_w));
    memset(m_l1_b,    0, sizeof(m_l1_b));
    memset(m_l2_w,    0, sizeof(m_l2_w));
    memset(m_l2_b,    0, sizeof(m_l2_b));
    memset(m_ft_bias, 0, sizeof(m_ft_bias));
    if (v_ft_w)    memset(v_ft_w,    0, ft_sz * sizeof(float));
    if (ft_w_vsamples) memset(ft_w_vsamples, 0, ft_sz * sizeof(uint16_t));
    if (v_psqt_w)  memset(v_psqt_w,  0, psqt_sz * sizeof(float));
    if (m_psqt_w)  memset(m_psqt_w,  0, psqt_sz * sizeof(float));
    t_adam = 0;
}

// ---------------------------------------------------------------------------
// nnue_forward_fp32 — FP32 forward pass, saves activations for backprop
// ---------------------------------------------------------------------------
void nnue_forward_fp32(const int16_t acc[2][NNUE_HALF_DIMS],
                       const int32_t psqt[2][NNUE_PSQT_BKTS],
                       bool wtm, NNUEActivations &act)
{
    int stm = wtm ? 1 : 0;  // WHITE=1, BLACK=0

    // 1. SqrCReLU from raw accumulator: pair (acc[i], acc[i+512]) for each perspective
    //    Layout: [stm_512 | opp_512]
    for (int p = 0; p < 2; p++) {
        int persp = (p == 0) ? stm : (stm ^ 1);
        float *out = act.l0_in + p * 512;
        const int16_t *a = acc[persp];
        for (int i = 0; i < 512; i++) {
            float va = (float)a[i];
            float vb = (float)a[i + 512];
            if (va < 0.0f) va = 0.0f; else if (va > 127.0f) va = 127.0f;
            if (vb < 0.0f) vb = 0.0f; else if (vb > 127.0f) vb = 127.0f;
            float sq = (va * vb) * (1.0f / 128.0f);  // >> 7
            out[i] = (sq > 127.0f) ? 127.0f : sq;
        }
    }

    // Layer stack from piece count is not available here; use stored stack index.
    // The caller fills act.stack before calling this function.
    int s = act.stack;

    // 2. FC0: [L0_INPUT → L0_SIZE] with FP32 weights
    for (int o = 0; o < NNUE_L0_SIZE; o++) {
        float sum = l0_biases_f32[s][o];
        const float *w = &l0_weights_f32[s][o * NNUE_L0_INPUT];
        for (int i = 0; i < NNUE_L0_INPUT; i++)
            sum += w[i] * act.l0_in[i];
        act.fc0_raw[o] = sum;
    }

    // 3. Dual activation of FC0 outputs 0..14 → FC1 input [0..29], padding [30..31]=0
    //    SqrCReLU: clamp(0,127, fc0_raw^2 >> 19)   (same formula as int path)
    //    CReLU:    clamp(0,127, fc0_raw >> 6)
    for (int o = 0; o < NNUE_L0_DIRECT; o++) {
        float raw = act.fc0_raw[o];
        // SqrCReLU (using float arithmetic, equivalent to int version)
        float sq = (raw * raw) * (1.0f / (1 << 19));
        act.fc1_in[o] = (sq < 0.0f) ? 0.0f : (sq > 127.0f) ? 127.0f : sq;
        // CReLU
        float v = raw * (1.0f / 64.0f);
        act.fc1_in[NNUE_L0_DIRECT + o] = (v < 0.0f) ? 0.0f : (v > 127.0f) ? 127.0f : v;
    }
    act.fc1_in[NNUE_L0_DIRECT * 2]     = 0.0f;
    act.fc1_in[NNUE_L0_DIRECT * 2 + 1] = 0.0f;

    // 4. FC1: [L1_PADDED → L1_SIZE]
    for (int o = 0; o < NNUE_L1_SIZE; o++) {
        float sum = l1_biases_f32[s][o];
        const float *w = &l1_weights_f32[s][o * NNUE_L1_PADDED];
        for (int i = 0; i < NNUE_L1_PADDED; i++)
            sum += w[i] * act.fc1_in[i];
        act.fc1_raw[o] = sum;
    }

    // 5. CReLU on FC1 output → FC2 input
    for (int o = 0; o < NNUE_L1_SIZE; o++) {
        float v = act.fc1_raw[o] * (1.0f / 64.0f);
        act.fc2_in[o] = (v < 0.0f) ? 0.0f : (v > 127.0f) ? 127.0f : v;
    }

    // 6. FC2: [L2_PADDED → 1]
    float fc2 = l2_bias_f32[s];
    for (int i = 0; i < NNUE_L2_PADDED; i++)
        fc2 += l2_weights_f32[s][i] * act.fc2_in[i];
    act.fc2_raw = fc2;

    // 7. Passthrough + final positional
    act.fwdOut    = act.fc0_raw[NNUE_L0_DIRECT] * (9600.0f / 8128.0f);
    act.positional = act.fc2_raw + act.fwdOut;

    // Record STM perspective for FT/PSQT backprop (WHITE=1, BLACK=0).
    act.stm_persp = (int8_t)stm;

    // PSQT diff is not included in activations (it is constant w.r.t. FC weights)
    (void)psqt;
}

// ---------------------------------------------------------------------------
// nnue_accumulate_gradients — backprop one position, add to grad arrays
// grad_scale = alpha * e_t * d_t * (1-d_t) / K * (100 / 5776)
// ---------------------------------------------------------------------------
void nnue_accumulate_gradients(const NNUEActivations &act, float grad_scale,
                               NNUEGradBuf *gb)
{
    if (!gb) gb = &g_grad;   // online / single-buffer default
    int s = act.stack;

    // 7. ∂loss/∂positional = grad_scale  (d_score_cp/d_positional = 100/5776 absorbed)
    float g_pos = grad_scale;

    // 6. FC2 backward: g_pos → grad of fc2_raw = g_pos
    float g_fc2_raw = g_pos;
    // grad w.r.t. FC2 weights and bias
    for (int i = 0; i < NNUE_L2_PADDED; i++)
        gb->grad_l2_w[s][i] += g_fc2_raw * act.fc2_in[i];
    gb->grad_l2_b[s] += g_fc2_raw;
    // grad w.r.t. fc2_in[i]
    float g_fc2_in[NNUE_L2_PADDED];
    for (int i = 0; i < NNUE_L2_PADDED; i++)
        g_fc2_in[i] = g_fc2_raw * l2_weights_f32[s][i];

    // 5. CReLU inverse: ∂fc2_in/∂fc1_raw = 1/64 if fc1_raw in (0, 127*64)
    float g_fc1_raw[NNUE_L1_SIZE];
    for (int o = 0; o < NNUE_L1_SIZE; o++) {
        float v = act.fc1_raw[o] * (1.0f / 64.0f);
        g_fc1_raw[o] = (v > 0.0f && v < 127.0f) ? g_fc2_in[o] * (1.0f / 64.0f) : 0.0f;
    }

    // 4. FC1 backward
    for (int o = 0; o < NNUE_L1_SIZE; o++) {
        if (g_fc1_raw[o] == 0.0f) continue;
        for (int i = 0; i < NNUE_L1_PADDED; i++)
            gb->grad_l1_w[s][o * NNUE_L1_PADDED + i] += g_fc1_raw[o] * act.fc1_in[i];
        gb->grad_l1_b[s][o] += g_fc1_raw[o];
    }
    // grad w.r.t. fc1_in[i]
    float g_fc1_in[NNUE_L1_PADDED] = {};
    for (int o = 0; o < NNUE_L1_SIZE; o++) {
        if (g_fc1_raw[o] == 0.0f) continue;
        const float *w = &l1_weights_f32[s][o * NNUE_L1_PADDED];
        for (int i = 0; i < NNUE_L1_PADDED; i++)
            g_fc1_in[i] += g_fc1_raw[o] * w[i];
    }

    // 3. Dual-activation inverse → g_fc0_raw[0..14]
    float g_fc0_raw[NNUE_L0_SIZE] = {};
    for (int o = 0; o < NNUE_L0_DIRECT; o++) {
        float raw = act.fc0_raw[o];
        // SqrCReLU gradient: d(clamp(0,127, raw^2/2^19))/d(raw) = 2*raw/2^19 when in range
        float sq = (raw * raw) * (1.0f / (1 << 19));
        if (sq > 0.0f && sq < 127.0f)
            g_fc0_raw[o] += g_fc1_in[o] * 2.0f * raw * (1.0f / (float)(1 << 19));
        // CReLU gradient: d(clamp(0,127, raw/64))/d(raw) = 1/64 when in range
        float v = raw * (1.0f / 64.0f);
        if (v > 0.0f && v < 127.0f)
            g_fc0_raw[o] += g_fc1_in[NNUE_L0_DIRECT + o] * (1.0f / 64.0f);
    }
    // Passthrough output[15]: ∂fwdOut/∂fc0_raw[15] = 9600/8128
    g_fc0_raw[NNUE_L0_DIRECT] += g_pos * (9600.0f / 8128.0f);

    // 2. FC0 backward — weights and biases
    for (int o = 0; o < NNUE_L0_SIZE; o++) {
        if (g_fc0_raw[o] == 0.0f) continue;
        for (int i = 0; i < NNUE_L0_INPUT; i++)
            gb->grad_l0_w[s][o * NNUE_L0_INPUT + i] += g_fc0_raw[o] * act.l0_in[i];
        gb->grad_l0_b[s][o] += g_fc0_raw[o];
    }

    // 1. Continue backward: FC0 inputs → accumulator → FT/PSQT weights
    // g_l0_in[i] = Σ_o g_fc0_raw[o] × l0_weights_f32[s][o×L0_INPUT+i]
    float g_l0_in[NNUE_L0_INPUT] = {};
    for (int o = 0; o < NNUE_L0_SIZE; o++) {
        if (g_fc0_raw[o] == 0.0f) continue;
        const float *w = &l0_weights_f32[s][o * NNUE_L0_INPUT];
        for (int i = 0; i < NNUE_L0_INPUT; i++)
            g_l0_in[i] += g_fc0_raw[o] * w[i];
    }

    // SqrCReLU backward:
    //   l0_in[p*512+j] = clamp(a[j],0,127) * clamp(a[j+512],0,127) / 128
    //   ∂l0_in/∂a[j]     = clamp(a[j+512],0,127) / 128  IFF 0 < a[j]     < 127, else 0
    //   ∂l0_in/∂a[j+512] = clamp(a[j],    0,127) / 128  IFF 0 < a[j+512] < 127, else 0
    // IMPORTANT: gradient is 0 when acc is saturated (≥127) OR dead (≤0).
    // Passing gradient through saturated neurons (the old `clo > 0` bug) caused a
    // positive-feedback loop: large biases → more saturation → incorrect gradient
    // pushes biases higher → crash.
    // l0_in layout: [stm_512 | opp_512]  where p=0 is stm, p=1 is opp.
    float g_acc[2][NNUE_HALF_DIMS] = {};
    int stm_p = (int)act.stm_persp;
    for (int p = 0; p < 2; p++) {
        int persp       = (p == 0) ? stm_p : (stm_p ^ 1);
        const float *gi = g_l0_in + p * 512;
        const int16_t *a = act.acc_raw[persp];
        float *g_a       = g_acc[persp];
        for (int j = 0; j < 512; j++) {
            float vlo = (float)a[j];
            float vhi = (float)a[j + 512];
            float clo = (vlo < 0.0f) ? 0.0f : (vlo > 127.0f) ? 127.0f : vlo;
            float chi = (vhi < 0.0f) ? 0.0f : (vhi > 127.0f) ? 127.0f : vhi;
            float g   = gi[j] * (1.0f / 128.0f);
            if (vlo > 0.0f && vlo < 127.0f) g_a[j]       += g * chi;
            if (vhi > 0.0f && vhi < 127.0f) g_a[j + 512] += g * clo;
        }
    }

    // FT weight gradient: for each active feature fi in perspective p:
    //   grad_ft_w[fi × HALF_DIMS + d] += g_acc[p][d]
    // PSQT gradient (only bucket `stack` is used by this position):
    //   psqt_diff = psqt[stm][stack] - psqt[opp][stack]
    //   ∂score_cp/∂psqt_diff = cp_factor/2 (half of the cp_factor used for positional)
    //   g_psqt_diff = grad_scale × 0.5  (grad_scale already includes cp_factor for positional)
    //   grad_psqt_w[fi × PSQT_BKTS + stack] += g_psqt_diff × (+1 for stm, -1 for opp)
    //   Adam normalises gradient magnitude; TDLEAF_ADAM_PSQT_LR0 governs the per-step size.
    float g_psqt_diff = grad_scale * 0.5f;
    for (int p = 0; p < 2; p++) {
        int persp       = (p == 0) ? stm_p : (stm_p ^ 1);
        float psqt_sign = (persp == stm_p) ? 1.0f : -1.0f;
        float *g_a      = g_acc[persp];
        for (int k = 0; k < (int)act.n_ft[persp]; k++) {
            int fi = act.ft_idx[persp][k];
            if (fi < 0 || fi >= NNUE_FT_INPUTS) continue;
            if (!gb->ft_dirty[fi]) {          // first touch of this row this batch/game
                gb->ft_dirty[fi] = true;
                if (gb->dirty_list) gb->dirty_list[gb->dirty_n++] = fi;
            }
            float *gfw = gb->grad_ft_w + (size_t)fi * NNUE_HALF_DIMS;
            for (int d = 0; d < NNUE_HALF_DIMS; d++)
                gfw[d] += g_a[d];
            gb->grad_psqt_w[fi * NNUE_PSQT_BKTS + s] +=
                g_psqt_diff * psqt_sign;
        }
    }

    // FT bias gradient: ∂loss/∂ft_biases[d] = Σ_persp g_acc[persp][d]
    // Both perspectives share the same bias vector, so gradients sum across them.
    for (int d = 0; d < NNUE_HALF_DIMS; d++)
        gb->grad_ft_bias[d] += (g_acc[0][d] + g_acc[1][d]);
}

// ---------------------------------------------------------------------------
// NNUEGradBuf helpers — used by the offline batch trainer for within-batch
// thread parallelism (docs/history/BT_PARALLEL_PLAN.md).  Each worker accumulates its
// slice of a batch into a private buffer (nnue_accumulate_gradients(..., wbuf));
// the reduce phase sums the workers into g_grad in worker index order (so a
// fixed thread count is deterministic), and the existing serial tail runs the
// usual clip/apply/requantize on g_grad.  apply zeroes g_grad, so it re-enters
// each batch clean; workers are re-zeroed via nnue_gradbuf_clear.
// ---------------------------------------------------------------------------
NNUEGradBuf *nnue_global_gradbuf() { return &g_grad; }

NNUEGradBuf *nnue_gradbuf_alloc()
{
    NNUEGradBuf *g = new NNUEGradBuf();   // FC grads + ft_bias zero-inited
    size_t ft_sz   = (size_t)NNUE_FT_INPUTS * NNUE_HALF_DIMS;
    size_t psqt_sz = (size_t)NNUE_FT_INPUTS * NNUE_PSQT_BKTS;
    g->grad_ft_w   = new float[ft_sz]();
    g->grad_psqt_w = new float[psqt_sz]();
    g->ft_dirty    = new bool [NNUE_FT_INPUTS]();
    g->dirty_list  = new int  [NNUE_FT_INPUTS];
    g->dirty_n     = 0;
    return g;
}

void nnue_gradbuf_free(NNUEGradBuf *g)
{
    if (!g) return;
    delete[] g->grad_ft_w;
    delete[] g->grad_psqt_w;
    delete[] g->ft_dirty;
    delete[] g->dirty_list;
    delete g;
}

// Reset a worker buffer for the next batch.  The FT/PSQT rows and their
// ft_dirty flags were already zeroed by nnue_gradbuf_merge_ft_rows (zero-on-
// merge: the reducer holds those cache lines anyway, so re-zeroing there is
// nearly free, where a separate O(dirty-rows) memset pass here was memory-
// bandwidth-bound) — only the dirty_list cursor and the dense FC grads +
// FT bias remain to clear.
void nnue_gradbuf_clear(NNUEGradBuf *g)
{
    g->dirty_n = 0;
    memset(g->grad_l0_w,    0, sizeof(g->grad_l0_w));
    memset(g->grad_l0_b,    0, sizeof(g->grad_l0_b));
    memset(g->grad_l1_w,    0, sizeof(g->grad_l1_w));
    memset(g->grad_l1_b,    0, sizeof(g->grad_l1_b));
    memset(g->grad_l2_w,    0, sizeof(g->grad_l2_w));
    memset(g->grad_l2_b,    0, sizeof(g->grad_l2_b));
    memset(g->grad_ft_bias, 0, sizeof(g->grad_ft_bias));
}

// Reduce (dense): add a worker's FC grads + FT bias into g_grad.  Call over all
// workers in index order from a single thread.
void nnue_gradbuf_merge_dense(const NNUEGradBuf *w)
{
    for (int s = 0; s < NNUE_LAYER_STACKS; s++) {
        for (int i = 0; i < NNUE_L0_SIZE * NNUE_L0_INPUT; i++)  g_grad.grad_l0_w[s][i] += w->grad_l0_w[s][i];
        for (int i = 0; i < NNUE_L0_SIZE; i++)                  g_grad.grad_l0_b[s][i] += w->grad_l0_b[s][i];
        for (int i = 0; i < NNUE_L1_SIZE * NNUE_L1_PADDED; i++) g_grad.grad_l1_w[s][i] += w->grad_l1_w[s][i];
        for (int i = 0; i < NNUE_L1_SIZE; i++)                  g_grad.grad_l1_b[s][i] += w->grad_l1_b[s][i];
        for (int i = 0; i < NNUE_L2_PADDED; i++)                g_grad.grad_l2_w[s][i] += w->grad_l2_w[s][i];
        g_grad.grad_l2_b[s] += w->grad_l2_b[s];
    }
    for (int d = 0; d < NNUE_HALF_DIMS; d++) g_grad.grad_ft_bias[d] += w->grad_ft_bias[d];
}

// Reduce (FT/PSQT): add a worker's dirty rows whose feature index is in
// [lo, hi) into g_grad, marking g_grad.ft_dirty.  Row-range partitioned across
// reducer threads (disjoint g_grad rows → no races); call over all workers in
// index order within each range for deterministic summation.  Zero-on-merge:
// each source row (and its ft_dirty flag) is re-zeroed right after being
// summed, while its cache lines are hot — this replaces the row-memset pass
// that nnue_gradbuf_clear used to do.  The ranges tile [0, NNUE_FT_INPUTS), so
// every dirty row of every worker is merged (and thus zeroed) exactly once;
// distinct reducer threads write disjoint index ranges of w's arrays, so the
// concurrent writes into the same worker buffer are race-free.  Only the
// dirty_list/dirty_n cursor is left for nnue_gradbuf_clear to reset.
void nnue_gradbuf_merge_ft_rows(NNUEGradBuf *w, int lo, int hi)
{
    for (int k = 0; k < w->dirty_n; k++) {
        int fi = w->dirty_list[k];
        if (fi < lo || fi >= hi) continue;
        float *sw = w->grad_ft_w      + (size_t)fi * NNUE_HALF_DIMS;
        float *dw = g_grad.grad_ft_w  + (size_t)fi * NNUE_HALF_DIMS;
        for (int d = 0; d < NNUE_HALF_DIMS; d++) { dw[d] += sw[d]; sw[d] = 0.0f; }
        float *sp = w->grad_psqt_w      + (size_t)fi * NNUE_PSQT_BKTS;
        float *dp = g_grad.grad_psqt_w  + (size_t)fi * NNUE_PSQT_BKTS;
        for (int b = 0; b < NNUE_PSQT_BKTS; b++) { dp[b] += sp[b]; sp[b] = 0.0f; }
        g_grad.ft_dirty[fi] = true;
        w->ft_dirty[fi] = false;
    }
}

// ---------------------------------------------------------------------------
// Pre-clip gradient-norm telemetry.  Tracks call count, fire count, running
// min/mean/max, and a log-spaced histogram so we can answer "is the L2 clip
// guarding outliers, or just renormalising every batch?".
// Bin i covers norms in [EDGES[i-1], EDGES[i]); bin 0 is [0, EDGES[0]); the
// last bin is [EDGES[last], +inf).
// ---------------------------------------------------------------------------
static const float CLIP_NORM_HIST_EDGES[] = {
    0.1f, 0.3f, 1.0f, 3.0f, 10.0f, 30.0f, 100.0f, 300.0f, 1000.0f,
};
static constexpr int CLIP_NORM_HIST_NEDGES = (int)(sizeof(CLIP_NORM_HIST_EDGES) / sizeof(float));
static constexpr int CLIP_NORM_HIST_NBINS  = CLIP_NORM_HIST_NEDGES + 1;
static const int   CLIP_STATS_REPORT_EVERY = 50;  // print a summary every N calls
static uint64_t g_clip_call_count = 0;
static uint64_t g_clip_fire_count = 0;
static double   g_clip_norm_sum   = 0.0;
static float    g_clip_norm_min   = HUGE_VALF;
static float    g_clip_norm_max   = 0.0f;
static float    g_clip_last_thr   = 0.0f;
static uint64_t g_clip_hist[CLIP_NORM_HIST_NBINS] = {};

static void nnue_clip_stats_print()
{
    if (g_clip_call_count == 0) return;
    double mean = g_clip_norm_sum / (double)g_clip_call_count;
    double fire_pct = 100.0 * (double)g_clip_fire_count / (double)g_clip_call_count;
    fprintf(stderr,
            "TDLeaf clip stats: N=%llu fires=%llu (%.1f%%) thr=%.2f norm min=%.3f mean=%.3f max=%.3f  hist:",
            (unsigned long long)g_clip_call_count,
            (unsigned long long)g_clip_fire_count,
            fire_pct, (double)g_clip_last_thr,
            (double)g_clip_norm_min, mean, (double)g_clip_norm_max);
    // First bin label: "<EDGES[0]"; middle bins: "<EDGES[i]"; last bin: ">=EDGES[last]"
    for (int i = 0; i < CLIP_NORM_HIST_NBINS; i++) {
        if (i < CLIP_NORM_HIST_NEDGES)
            fprintf(stderr, " <%g:%llu", (double)CLIP_NORM_HIST_EDGES[i],
                    (unsigned long long)g_clip_hist[i]);
        else
            fprintf(stderr, " >=%g:%llu", (double)CLIP_NORM_HIST_EDGES[CLIP_NORM_HIST_NEDGES-1],
                    (unsigned long long)g_clip_hist[i]);
    }
    fprintf(stderr, "\n");
}

// Public: dump the running clip stats (e.g. at session end / flush).
// Non-destructive — does not reset counters.
void nnue_clip_gradient_stats_report()
{
    nnue_clip_stats_print();
}

// ---------------------------------------------------------------------------
// nnue_reset_optimizer_state — discard the persisted Adam moments and restart
// bias correction from this session's own step count.
//
// Call at the start of a training session whose objective differs from the one
// that last wrote the .tdleaf.bin (i.e. the online learner, or the offline batch
// trainer).  Weights and per-weight counts are untouched -- only m, v and the
// bias-correction clock.  v re-estimates E[g^2] within ~1/(1-beta2) steps and,
// because eff_t is capped to t_session, every step from the first is the
// intended magnitude rather than the scale ratio between the two objectives.
// ---------------------------------------------------------------------------
void nnue_reset_optimizer_state()
{
    memset(v_l0_w, 0, sizeof(v_l0_w)); memset(m_l0_w, 0, sizeof(m_l0_w));
    memset(v_l0_b, 0, sizeof(v_l0_b)); memset(m_l0_b, 0, sizeof(m_l0_b));
    memset(v_l1_w, 0, sizeof(v_l1_w)); memset(m_l1_w, 0, sizeof(m_l1_w));
    memset(v_l1_b, 0, sizeof(v_l1_b)); memset(m_l1_b, 0, sizeof(m_l1_b));
    memset(v_l2_w, 0, sizeof(v_l2_w)); memset(m_l2_w, 0, sizeof(m_l2_w));
    memset(v_l2_b, 0, sizeof(v_l2_b)); memset(m_l2_b, 0, sizeof(m_l2_b));
    memset(v_ft_bias, 0, sizeof(v_ft_bias));
    memset(m_ft_bias, 0, sizeof(m_ft_bias));

    const size_t psqt_sz = (size_t)NNUE_FT_INPUTS * NNUE_PSQT_BKTS;
    if (v_psqt_w) memset(v_psqt_w, 0, psqt_sz * sizeof(float));
    if (m_psqt_w) memset(m_psqt_w, 0, psqt_sz * sizeof(float));

    // FT weight v is already zeroed at startup; clearing ft_v_warmed routes
    // every row through the existing cold-row bc2 rather than the warm one.
    if (ft_v_warmed) memset(ft_v_warmed, 0, NNUE_FT_INPUTS * sizeof(bool));

    t_session    = 0;
    t_ft_session = 0;
    opt_cold     = true;

    fprintf(stderr, "TDLeaf: optimizer moments reset for this session "
                    "(weights and counts kept; bias correction restarts)\n");
}

// ---------------------------------------------------------------------------
// nnue_scale_gradients — multiply every accumulated gradient by s.
//
// Used to turn the SUMMED gradient into a per-sample MEAN before the Adam step,
// so that the accumulated scale no longer depends on how many positions the
// caller happened to batch (512 offline vs ~1203 online).  Called AFTER
// nnue_clip_gradients so the clip threshold and its telemetry keep their
// historical (summed) meaning and remain comparable with past logs.
// ---------------------------------------------------------------------------
void nnue_scale_gradients(float s)
{
    if (s == 1.0f) return;
    for (int st = 0; st < NNUE_LAYER_STACKS; st++) {
        for (int i = 0; i < NNUE_L0_SIZE * NNUE_L0_INPUT; i++) grad_l0_w[st][i] *= s;
        for (int i = 0; i < NNUE_L0_SIZE; i++)                 grad_l0_b[st][i] *= s;
        for (int i = 0; i < NNUE_L1_SIZE * NNUE_L1_PADDED; i++) grad_l1_w[st][i] *= s;
        for (int i = 0; i < NNUE_L1_SIZE; i++)                 grad_l1_b[st][i] *= s;
        for (int i = 0; i < NNUE_L2_PADDED; i++)               grad_l2_w[st][i] *= s;
        grad_l2_b[st] *= s;
    }
    for (int i = 0; i < NNUE_HALF_DIMS; i++) grad_ft_bias[i] *= s;
    if (ft_dirty && grad_ft_w) {
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
            if (!ft_dirty[fi]) continue;
            float *gw = grad_ft_w + (size_t)fi * NNUE_HALF_DIMS;
            for (int d = 0; d < NNUE_HALF_DIMS; d++) gw[d] *= s;
        }
    }
    if (ft_dirty && grad_psqt_w) {
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
            if (!ft_dirty[fi]) continue;
            float *gp = grad_psqt_w + (size_t)fi * NNUE_PSQT_BKTS;
            for (int k = 0; k < NNUE_PSQT_BKTS; k++) gp[k] *= s;
        }
    }
}

// ---------------------------------------------------------------------------
// nnue_clip_gradients — compute global L2 norm of all gradient arrays and
// scale all gradients by max_norm/norm if the norm exceeds max_norm.
// Returns the pre-clip norm.  If max_norm <= 0, does nothing (returns 0).
// ---------------------------------------------------------------------------
float nnue_clip_gradients(float max_norm)
{
    if (max_norm <= 0.0f) return 0.0f;

    // Compute global L2 norm across all gradient arrays (use double to avoid overflow).
    double sum_sq = 0.0;
    for (int s = 0; s < NNUE_LAYER_STACKS; s++) {
        for (int i = 0; i < NNUE_L0_SIZE * NNUE_L0_INPUT; i++)
            sum_sq += (double)grad_l0_w[s][i] * grad_l0_w[s][i];
        for (int i = 0; i < NNUE_L0_SIZE; i++)
            sum_sq += (double)grad_l0_b[s][i] * grad_l0_b[s][i];
        for (int i = 0; i < NNUE_L1_SIZE * NNUE_L1_PADDED; i++)
            sum_sq += (double)grad_l1_w[s][i] * grad_l1_w[s][i];
        for (int i = 0; i < NNUE_L1_SIZE; i++)
            sum_sq += (double)grad_l1_b[s][i] * grad_l1_b[s][i];
        for (int i = 0; i < NNUE_L2_PADDED; i++)
            sum_sq += (double)grad_l2_w[s][i] * grad_l2_w[s][i];
        sum_sq += (double)grad_l2_b[s] * grad_l2_b[s];
    }
    // FT weight gradients (only dirty rows).
    if (ft_dirty && grad_ft_w) {
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
            if (!ft_dirty[fi]) continue;
            const float *gw = grad_ft_w + (size_t)fi * NNUE_HALF_DIMS;
            for (int d = 0; d < NNUE_HALF_DIMS; d++)
                sum_sq += (double)gw[d] * gw[d];
        }
    }
    // PSQT gradients (only dirty rows).
    if (ft_dirty && grad_psqt_w) {
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
            if (!ft_dirty[fi]) continue;
            const float *gpw = grad_psqt_w + (size_t)fi * NNUE_PSQT_BKTS;
            for (int b = 0; b < NNUE_PSQT_BKTS; b++)
                sum_sq += (double)gpw[b] * gpw[b];
        }
    }
    // FT bias gradients.
    for (int d = 0; d < NNUE_HALF_DIMS; d++)
        sum_sq += (double)grad_ft_bias[d] * grad_ft_bias[d];

    float norm = (float)sqrt(sum_sq);

    // Telemetry: tally call, fire, distribution.  Periodic summary every
    // CLIP_STATS_REPORT_EVERY calls; per-fire spam removed.
    g_clip_call_count++;
    g_clip_norm_sum += norm;
    if (norm < g_clip_norm_min) g_clip_norm_min = norm;
    if (norm > g_clip_norm_max) g_clip_norm_max = norm;
    g_clip_last_thr = max_norm;
    {
        int bin = 0;
        while (bin < CLIP_NORM_HIST_NEDGES && norm >= CLIP_NORM_HIST_EDGES[bin]) bin++;
        g_clip_hist[bin]++;
    }
    if (norm > max_norm) g_clip_fire_count++;
    if ((g_clip_call_count % CLIP_STATS_REPORT_EVERY) == 0) nnue_clip_stats_print();

    if (norm <= max_norm) return norm;

    // Scale all gradients by max_norm/norm.
    float scale = max_norm / norm;
    for (int s = 0; s < NNUE_LAYER_STACKS; s++) {
        for (int i = 0; i < NNUE_L0_SIZE * NNUE_L0_INPUT; i++) grad_l0_w[s][i] *= scale;
        for (int i = 0; i < NNUE_L0_SIZE; i++)                 grad_l0_b[s][i] *= scale;
        for (int i = 0; i < NNUE_L1_SIZE * NNUE_L1_PADDED; i++) grad_l1_w[s][i] *= scale;
        for (int i = 0; i < NNUE_L1_SIZE; i++)                 grad_l1_b[s][i] *= scale;
        for (int i = 0; i < NNUE_L2_PADDED; i++)               grad_l2_w[s][i] *= scale;
        grad_l2_b[s] *= scale;
    }
    if (ft_dirty && grad_ft_w) {
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
            if (!ft_dirty[fi]) continue;
            float *gw = grad_ft_w + (size_t)fi * NNUE_HALF_DIMS;
            for (int d = 0; d < NNUE_HALF_DIMS; d++) gw[d] *= scale;
        }
    }
    if (ft_dirty && grad_psqt_w) {
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
            if (!ft_dirty[fi]) continue;
            float *gpw = grad_psqt_w + (size_t)fi * NNUE_PSQT_BKTS;
            for (int b = 0; b < NNUE_PSQT_BKTS; b++) gpw[b] *= scale;
        }
    }
    for (int d = 0; d < NNUE_HALF_DIMS; d++) grad_ft_bias[d] *= scale;

    return norm;
}

// ---------------------------------------------------------------------------
// Step-clip telemetry — write one line per Adam batch to
// <engine_cfg.exec_path>tdleaf_telemetry.log, then reset the accumulators.
// Written to a file (not stderr) because cutechess-cli captures engine stderr
// internally; our telemetry would otherwise be invisible.  Multiple concurrent
// training engines share the same file path: each opens it in append mode, and
// Linux guarantees atomic appends up to PIPE_BUF (4 KB), so line granularity
// is preserved across processes without explicit locking.
//
// Single fprintf + fflush per line = one write() syscall.  File handle is
// cached across calls (reopened lazily on first use).
// Disabled at compile time with -D TDLEAF_LOG_STEP_CLIPS=0 (the default).
//
// MUST be called by BOTH apply paths.  The reset lives here rather than at the
// call sites so the parallel path cannot zero the counters without emitting
// them first — which is exactly what it used to do, leaving --bt-threads > 1
// (i.e. all production offline training) silently producing no telemetry.
// ---------------------------------------------------------------------------
static void nnue_emit_step_clip_telemetry()
{
#if TDLEAF_LOG_STEP_CLIPS
    {
        // engine_cfg is declared in extern.h, already included via the unity build.
        static FILE *tele_fp = nullptr;
        if (tele_fp == nullptr) {
            char path[FILENAME_MAX + 64];
            snprintf(path, sizeof(path), "%stdleaf_telemetry.log", engine_cfg.exec_path);
            tele_fp = fopen(path, "a");
            // If fopen failed (e.g., read-only dir), silently skip — telemetry
            // is best-effort; the engine must not die over it.
        }
        if (tele_fp) {
            fprintf(tele_fp,
                    "[tdleaf step-clip] t_adam=%u  n_ft=%llu meanFT=%.3f  max|step| FC=%.2f FT=%.2f FTB=%.2f PSQT=%.2f  "
                    "clips FC=%llu FT=%llu FTB=%llu PSQT=%llu  (clip=%.1f)\n",
                    (unsigned)t_adam,
                    (unsigned long long)step_n_ft,
                    step_n_ft ? (double)(step_sum_ft / (double)step_n_ft) : 0.0,
                    step_max_fc, step_max_ft, step_max_ft_bias, step_max_psqt,
                    (unsigned long long)step_clips_fc,
                    (unsigned long long)step_clips_ft,
                    (unsigned long long)step_clips_ft_bias,
                    (unsigned long long)step_clips_psqt,
                    (double)TDLEAF_ADAM_STEP_CLIP);
            fflush(tele_fp);
        }
    }
#endif
    step_max_fc = step_max_ft = step_max_ft_bias = step_max_psqt = 0.0f;
    step_sum_ft = 0.0; step_n_ft = 0;
    step_clips_fc = step_clips_ft = step_clips_ft_bias = step_clips_psqt = 0;
}

// ---------------------------------------------------------------------------
// nnue_apply_gradients — update FP32 weights from accumulators, increment counts,
//                        then zero the accumulators.
// Only weights that received a non-zero gradient this game are updated / counted.
// ---------------------------------------------------------------------------
static void nnue_apply_gradients_sparse(float lr_scale);   // below

void nnue_apply_gradients(float lr_scale)
{
    // Sparse online updates replace this whole step when enabled (learner only;
    // the batch trainer never sets them).  Off, this function is unchanged.
    if (nnue_sparse_active()) { nnue_apply_gradients_sparse(lr_scale); return; }

    t_adam++;
    t_ft_session++;
    t_session++;

    // FT RMSProp bias-correction — two bc2 values to handle mixed warmed/fresh rows.
    //
    // "Cold" rows: v_ft_w was zeroed at startup (not loaded from disk).  Use
    // min(t_adam, t_ft_session) so bc2 tracks the actual sample count rather than
    // the persisted t_adam, preventing ~31× oversized first steps.
    //
    // "Warm" rows: v_ft_w was restored from disk (ft_v_warmed[fi] == true).  The
    // saved v is already a reliable estimate of E[g²] calibrated against t_adam
    // steps.  Using t_ft_session here would under-correct bc2 (bc2_small → v/bc2
    // >> E[g²] → step >> LR), so we use t_adam directly.
    const uint32_t ft_t        = std::min(t_adam, t_ft_session);
    const float    ft_bc2_cold  = 1.0f - powf(TDLEAF_ADAM_BETA2, (float)ft_t);
    const float    ft_bc2_warm  = 1.0f - powf(TDLEAF_ADAM_BETA2, (float)t_adam);

    // Linear LR warmup over the first TDLEAF_ADAM_WARMUP Adam steps.  Applied to
    // EVERY category (FC weights and biases, FT weights and biases, PSQT) so no
    // section is released at full rate while the others are still ramping.
    const uint32_t warm_t = nnue_warm_t();
    const bool  global_warmup_active =
        (TDLEAF_ADAM_WARMUP > 0 && warm_t <= (uint32_t)TDLEAF_ADAM_WARMUP);
    const float warmup_factor = global_warmup_active
        ? (float)warm_t / (float)TDLEAF_ADAM_WARMUP
        : 1.0f;

    // Legacy per-session FT-weight ramp.  Superseded by the uniform warmup above
    // whenever that warmup is ramping -- applying both would double-ramp FT
    // ((t/N)^2 against every other section's t/N) and break the "same warmup
    // everywhere" property.
    //
    // This guard used to key on opt_cold, i.e. on --opt-reset alone.  That
    // missed the case that matters: a FRESH --init-nnue net has t_adam = 0, so
    // the global warmup fires (for the first time ever -- it is keyed on the
    // PERSISTED t_adam, see 7.10.3) while opt_cold is false, and FT was double
    // ramped for the whole ramp.  Integrated over it that is 1/3 of full LR
    // against everything else's 1/2.  Keying on global_warmup_active is what the
    // comment always meant: one ramp at a time.  From leg 2 on, t_adam > N so
    // the global warmup is inactive and this per-restart ramp resumes its job.
    const float ft_session_factor = (opt_cold || global_warmup_active) ? 1.0f :
        ((TDLEAF_FT_SESSION_WARMUP > 0 && t_ft_session <= (uint32_t)TDLEAF_FT_SESSION_WARMUP)
        ? (float)t_ft_session / (float)TDLEAF_FT_SESSION_WARMUP
        : 1.0f);

    // Effective LRs.  lr_scale applied uniformly to all categories; the online
    // path passes 1.0, the offline batch trainer passes its --bt-lr.
    // FC LRs are split four ways:
    //   fc_lr      — FC0 weights (int8 RMS ~3.9)
    //   fc1_lr     — FC1 weights (int8 RMS ~3.0 at init, ~6.7 at 7e6 games)
    //   fc2_lr     — FC2 weights (int8 scale ~68; final 32→1 layer)
    //   fc_bias_lr — FC0/FC1/FC2 biases (int32 scale ~1500)
    // The split lets each section move at roughly the same fractional rate
    // per Adam step despite very different weight magnitudes.
    const float fc_lr      = lr_scale * warmup_factor * TDLEAF_ADAM_LR0;
    const float fc1_lr     = lr_scale * warmup_factor * TDLEAF_ADAM_FC1_LR0;
    const float fc2_lr     = lr_scale * warmup_factor * TDLEAF_ADAM_FC2_LR0;
    const float fc_bias_lr = lr_scale * warmup_factor * TDLEAF_ADAM_FC_BIAS_LR0;
    const float ft_lr      = lr_scale * warmup_factor * ft_session_factor * TDLEAF_ADAM_FT_LR0;
    const float ft_bias_lr = lr_scale * warmup_factor * TDLEAF_ADAM_FT_BIAS_LR0;
    const float psqt_lr    = lr_scale * warmup_factor * TDLEAF_ADAM_PSQT_LR0;

    // Full Adam step for FC layers, PSQT and FT biases.  These are thin wrappers
    // over nnue_adam_step (above) — the SINGLE implementation shared with the
    // parallel apply path — differing only in learning rate and which telemetry
    // accumulators they feed.
    //
    // They used to be three verbatim copies of that routine.  That duplication
    // was a live trap: raising the bc1 skip threshold from 20 to 60 touched only
    // nnue_adam_step, so the corrected value reached the offline
    // --bt-threads > 1 arm while the ONLINE / trajectory-learner arm (which
    // reaches Adam through this serial function) silently kept the old value —
    // breaking the serial/parallel bit-identity documented at the parallel
    // apply, in exactly the direction the fix was written to remove.  Keep these
    // as delegations; do not re-inline the arithmetic.
    auto do_step = [&](float g, float &m, float &v, uint32_t cnt, float lr) -> float {
        return nnue_adam_step(g, m, v, cnt, lr, step_max_fc, step_clips_fc);
    };
    auto do_step_psqt = [&](float g, float &m, float &v, uint32_t cnt) -> float {
        return nnue_adam_step(g, m, v, cnt, psqt_lr, step_max_psqt, step_clips_psqt);
    };

    for (int s = 0; s < NNUE_LAYER_STACKS; s++) {
        // FC0 weights — fc_lr (int8 scale ~5)
        for (int i = 0; i < NNUE_L0_SIZE * NNUE_L0_INPUT; i++) {
            if (grad_l0_w[s][i] != 0.0f) {
                float dw = do_step(grad_l0_w[s][i], m_l0_w[s][i], v_l0_w[s][i], l0_weights_cnt[s][i], fc_lr);
                // AdamW: decoupled weight decay (weights only, not biases).
                // Scaled by the SAME LR used for the gradient step so the
                // relative pull-to-zero is constant across sections.
                float wd = TDLEAF_WEIGHT_DECAY * fc_lr * l0_weights_f32[s][i];
                l0_weights_f32[s][i] -= dw + wd;
                // Clamp float shadow to int8 range: prevents zombie weights where the float
                // shadow drifts beyond ±127 while the requantised inference value is stuck.
                if (l0_weights_f32[s][i] >  127.0f) l0_weights_f32[s][i] =  127.0f;
                if (l0_weights_f32[s][i] < -127.0f) l0_weights_f32[s][i] = -127.0f;
                l0_weights_cnt[s][i]++;
            }
        }
        // FC0 biases — fc_bias_lr (int32 scale ~2000)
        for (int i = 0; i < NNUE_L0_SIZE; i++) {
            if (grad_l0_b[s][i] != 0.0f) {
                float dw = do_step(grad_l0_b[s][i], m_l0_b[s][i], v_l0_b[s][i], l0_biases_cnt[s][i], fc_bias_lr);
                l0_biases_f32[s][i] -= dw;
                l0_biases_cnt[s][i]++;
            }
        }
        // FC1 weights — fc1_lr (int8 scale ~9)
        for (int i = 0; i < NNUE_L1_SIZE * NNUE_L1_PADDED; i++) {
            if (grad_l1_w[s][i] != 0.0f) {
                float dw = do_step(grad_l1_w[s][i], m_l1_w[s][i], v_l1_w[s][i], l1_weights_cnt[s][i], fc1_lr);
                float wd = TDLEAF_WEIGHT_DECAY * fc1_lr * l1_weights_f32[s][i];
                l1_weights_f32[s][i] -= dw + wd;
                // Clamp float shadow to int8 range (same reason as FC0).
                if (l1_weights_f32[s][i] >  127.0f) l1_weights_f32[s][i] =  127.0f;
                if (l1_weights_f32[s][i] < -127.0f) l1_weights_f32[s][i] = -127.0f;
                l1_weights_cnt[s][i]++;
            }
        }
        // FC1 biases — fc_bias_lr (int32 scale ~1500)
        for (int i = 0; i < NNUE_L1_SIZE; i++) {
            if (grad_l1_b[s][i] != 0.0f) {
                float dw = do_step(grad_l1_b[s][i], m_l1_b[s][i], v_l1_b[s][i], l1_biases_cnt[s][i], fc_bias_lr);
                l1_biases_f32[s][i] -= dw;
                l1_biases_cnt[s][i]++;
            }
        }
        // FC2 weights — fc2_lr (int8 scale ~68; final 32→1 layer has higher
        // leverage per weight, so weights converge larger and need a larger LR).
        for (int i = 0; i < NNUE_L2_PADDED; i++) {
            if (grad_l2_w[s][i] != 0.0f) {
                float dw = do_step(grad_l2_w[s][i], m_l2_w[s][i], v_l2_w[s][i], l2_weights_cnt[s][i], fc2_lr);
                float wd = TDLEAF_WEIGHT_DECAY * fc2_lr * l2_weights_f32[s][i];
                l2_weights_f32[s][i] -= dw + wd;
                // Clamp float shadow to int8 range (same reason as FC0/FC1).
                if (l2_weights_f32[s][i] >  127.0f) l2_weights_f32[s][i] =  127.0f;
                if (l2_weights_f32[s][i] < -127.0f) l2_weights_f32[s][i] = -127.0f;
                l2_weights_cnt[s][i]++;
            }
        }
        // FC2 bias — fc_bias_lr (int32 scale ~860)
        if (grad_l2_b[s] != 0.0f) {
            float dw = do_step(grad_l2_b[s], m_l2_b[s], v_l2_b[s], l2_bias_cnt[s], fc_bias_lr);
            l2_bias_f32[s] -= dw;
            l2_bias_cnt[s]++;
        }
    }
    memset(grad_l0_w, 0, sizeof(grad_l0_w));
    memset(grad_l0_b, 0, sizeof(grad_l0_b));
    memset(grad_l1_w, 0, sizeof(grad_l1_w));
    memset(grad_l1_b, 0, sizeof(grad_l1_b));
    memset(grad_l2_w, 0, sizeof(grad_l2_w));
    memset(grad_l2_b, 0, sizeof(grad_l2_b));

    // FT/PSQT: only iterate over dirty feature rows (sparse update).  Under
    // pure-PSQT the bucketed PSQT is the sole material channel and moves freely
    // — no gradient mean-centering or post-Adam dw centering is applied.
    // Record the touched rows so nnue_requantize_fc_applied() can re-quantize
    // only these (the batch trainer's fast path).
    g_applied_ft_rows.clear();
    if (ft_dirty) {
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
            if (!ft_dirty[fi]) continue;
            // FT weights — per-weight RMSProp (no m; FT rows are too sparse for
            // first-moment to carry useful directional signal).
            float    *fw  = ft_weights_f32 + (size_t)fi * NNUE_HALF_DIMS;
            float    *gw  = grad_ft_w      + (size_t)fi * NNUE_HALF_DIMS;
            uint32_t *cnt = ft_weights_cnt + (size_t)fi * NNUE_HALF_DIMS;
            if (v_ft_w) {
                // PER-WEIGHT bias correction.  This used to divide by a bc2 built
                // from a GLOBAL session counter, while each FT row only updates
                // when its feature is active -- so a row's FIRST update was
                // corrected as though it were its t-th, and its step came out
                // sqrt(bc2/(1-beta2)) too large: ~3x at t=10, ~29x at t=2000, and
                // 31.6x (clipped to TDLEAF_ADAM_STEP_CLIP) on the warm path where
                // bc2 == 1.  Measured: FT mean step 4.6 -> 28.2 across a 30k run
                // with 3,183 clips in the last third, while FC/FTB/PSQT never
                // clipped.  See docs/history/Online_Learning_Investigation.md 7.11.
                uint16_t *vs = ft_w_vsamples + (size_t)fi * NNUE_HALF_DIMS;
                float *vw = v_ft_w + (size_t)fi * NNUE_HALF_DIMS;
                for (int d = 0; d < NNUE_HALF_DIMS; d++) {
                    if (gw[d] != 0.0f) {
                        vw[d] = TDLEAF_ADAM_BETA2 * vw[d]
                               + (1.0f - TDLEAF_ADAM_BETA2) * gw[d] * gw[d];
                        // v's own sample count: the persisted lifetime count when
                        // v came back from disk, else this session's updates.
                        const uint32_t eff = (uint32_t)vs[d] + 1;
                        if (vs[d] != 0xFFFF) vs[d]++;
                        float sv   = sqrtf(vw[d] / nnue_bc2(eff)) + TDLEAF_ADAM_EPS;
                        float step = gw[d] / sv;
                        step_sum_ft += fabsf(step); step_n_ft++;
                        step = clip_adam_step(step, step_max_ft, step_clips_ft);
                        float dw = ft_lr * step;
                        // AdamW: decoupled weight decay (FT weights, not biases/PSQT)
                        float wd = TDLEAF_WEIGHT_DECAY * ft_lr * fw[d];
                        fw[d] -= dw + wd;
                        cnt[d]++;
                        gw[d] = 0.0f;
                    }
                }
            }
            // PSQT weights — full Adam per-weight (only 8 buckets per row).
            {
                float    *pw   = psqt_weights_f32 + (size_t)fi * NNUE_PSQT_BKTS;
                float    *gpw  = grad_psqt_w      + (size_t)fi * NNUE_PSQT_BKTS;
                uint32_t *pcnt = psqt_weights_cnt + (size_t)fi * NNUE_PSQT_BKTS;
                for (int b = 0; b < NNUE_PSQT_BKTS; b++) {
                    if (gpw[b] != 0.0f && m_psqt_w && v_psqt_w) {
                        size_t vi = (size_t)fi * NNUE_PSQT_BKTS + b;
                        float dw = do_step_psqt(gpw[b], m_psqt_w[vi], v_psqt_w[vi], pcnt[b]);
                        pw[b] -= dw;
                        pcnt[b]++;
                        gpw[b] = 0.0f;
                    }
                }
            }
            ft_dirty[fi] = false;
            g_applied_ft_rows.push_back(fi);
        }
    }

    // FT bias update — full Adam per-dimension, reduced LR to prevent dying-ReLU.
    // FT biases are dense (updated ~200×/game) while FT weights are sparse (~8/5000g).
    // Without a reduced LR, biases race ahead, suppressing dimensions before the
    // FT weights have learned useful features — the classic dying-ReLU problem.
    auto do_step_ft_bias = [&](float g, float &m, float &v, uint32_t cnt) -> float {
        return nnue_adam_step(g, m, v, cnt, ft_bias_lr, step_max_ft_bias, step_clips_ft_bias);
    };
    for (int d = 0; d < NNUE_HALF_DIMS; d++) {
        if (grad_ft_bias[d] == 0.0f) continue;
        float dw = do_step_ft_bias(grad_ft_bias[d], m_ft_bias[d], v_ft_bias[d], ft_bias_cnt[d]);
        ft_biases_f32[d] -= dw;
        ft_bias_cnt[d]++;
        grad_ft_bias[d] = 0.0f;
        ft_biases[d] = (int16_t)std::max(-32767.0f,
                                std::min( 32767.0f, roundf(ft_biases_f32[d])));
    }

    nnue_emit_step_clip_telemetry();
}

// ===========================================================================
// Parallel apply (offline batch trainer only).  The FC-layer Adam over the 8
// material-bucket stacks and the FT/PSQT row Adam are the dominant per-batch
// cost, and both are embarrassingly parallel — the 8 stacks touch disjoint
// weight/moment arrays, and the FT rows partition by feature index.  The
// helpers below mirror the per-stack / per-row bodies of nnue_apply_gradients
// (which is left untouched, so the online path and --bt-threads 1 keep its
// exact, tested behaviour) and are driven by nnue_apply_gradients_parallel
// through a caller-supplied parallel-for.  Each weight's update is independent
// of the thread that performs it, so the result is bit-identical to the serial
// path for the same input gradients — only telemetry maxima/counts are merged.
// ===========================================================================

// Advance the Adam step counters and compute this step's LR constants.
static NNUEApplyParams nnue_apply_compute_params(float lr_scale)
{
    t_adam++;
    t_ft_session++;
    t_session++;
    const uint32_t ft_t       = std::min(t_adam, t_ft_session);
    const uint32_t warm_t = nnue_warm_t();
    // Must mirror the serial path exactly (see the long note there): one ramp at
    // a time, keyed on whether the global warmup is active -- NOT on opt_cold,
    // which misses the fresh --init-nnue case.
    const bool  global_warmup_active =
        (TDLEAF_ADAM_WARMUP > 0 && warm_t <= (uint32_t)TDLEAF_ADAM_WARMUP);
    const float warmup_factor = global_warmup_active
        ? (float)warm_t / (float)TDLEAF_ADAM_WARMUP : 1.0f;
    const float ft_session_factor = (opt_cold || global_warmup_active) ? 1.0f :
        ((TDLEAF_FT_SESSION_WARMUP > 0 && t_ft_session <= (uint32_t)TDLEAF_FT_SESSION_WARMUP)
        ? (float)t_ft_session / (float)TDLEAF_FT_SESSION_WARMUP : 1.0f);
    NNUEApplyParams p;
    p.fc_lr       = lr_scale * warmup_factor * TDLEAF_ADAM_LR0;
    p.fc1_lr      = lr_scale * warmup_factor * TDLEAF_ADAM_FC1_LR0;
    p.fc2_lr      = lr_scale * warmup_factor * TDLEAF_ADAM_FC2_LR0;
    p.fc_bias_lr  = lr_scale * warmup_factor * TDLEAF_ADAM_FC_BIAS_LR0;
    p.ft_lr       = lr_scale * warmup_factor * ft_session_factor * TDLEAF_ADAM_FT_LR0;
    p.ft_bias_lr  = lr_scale * warmup_factor * TDLEAF_ADAM_FT_BIAS_LR0;
    p.psqt_lr     = lr_scale * warmup_factor * TDLEAF_ADAM_PSQT_LR0;
    p.ft_bc2_cold = 1.0f - powf(TDLEAF_ADAM_BETA2, (float)ft_t);
    p.ft_bc2_warm = 1.0f - powf(TDLEAF_ADAM_BETA2, (float)t_adam);
    return p;
}

// One FC stack: FC0/FC1/FC2 weights + biases (mirrors the serial FC loop body).
static void nnue_apply_fc_stack(int s, const NNUEApplyParams &p,
                                float &smax, uint64_t &sclip)
{
    for (int i = 0; i < NNUE_L0_SIZE * NNUE_L0_INPUT; i++)
        if (grad_l0_w[s][i] != 0.0f) {
            float dw = nnue_adam_step(grad_l0_w[s][i], m_l0_w[s][i], v_l0_w[s][i], l0_weights_cnt[s][i], p.fc_lr, smax, sclip);
            float wd = TDLEAF_WEIGHT_DECAY * p.fc_lr * l0_weights_f32[s][i];
            l0_weights_f32[s][i] -= dw + wd;
            if (l0_weights_f32[s][i] >  127.0f) l0_weights_f32[s][i] =  127.0f;
            if (l0_weights_f32[s][i] < -127.0f) l0_weights_f32[s][i] = -127.0f;
            l0_weights_cnt[s][i]++;
        }
    for (int i = 0; i < NNUE_L0_SIZE; i++)
        if (grad_l0_b[s][i] != 0.0f) {
            float dw = nnue_adam_step(grad_l0_b[s][i], m_l0_b[s][i], v_l0_b[s][i], l0_biases_cnt[s][i], p.fc_bias_lr, smax, sclip);
            l0_biases_f32[s][i] -= dw;
            l0_biases_cnt[s][i]++;
        }
    for (int i = 0; i < NNUE_L1_SIZE * NNUE_L1_PADDED; i++)
        if (grad_l1_w[s][i] != 0.0f) {
            float dw = nnue_adam_step(grad_l1_w[s][i], m_l1_w[s][i], v_l1_w[s][i], l1_weights_cnt[s][i], p.fc1_lr, smax, sclip);
            float wd = TDLEAF_WEIGHT_DECAY * p.fc1_lr * l1_weights_f32[s][i];
            l1_weights_f32[s][i] -= dw + wd;
            if (l1_weights_f32[s][i] >  127.0f) l1_weights_f32[s][i] =  127.0f;
            if (l1_weights_f32[s][i] < -127.0f) l1_weights_f32[s][i] = -127.0f;
            l1_weights_cnt[s][i]++;
        }
    for (int i = 0; i < NNUE_L1_SIZE; i++)
        if (grad_l1_b[s][i] != 0.0f) {
            float dw = nnue_adam_step(grad_l1_b[s][i], m_l1_b[s][i], v_l1_b[s][i], l1_biases_cnt[s][i], p.fc_bias_lr, smax, sclip);
            l1_biases_f32[s][i] -= dw;
            l1_biases_cnt[s][i]++;
        }
    for (int i = 0; i < NNUE_L2_PADDED; i++)
        if (grad_l2_w[s][i] != 0.0f) {
            float dw = nnue_adam_step(grad_l2_w[s][i], m_l2_w[s][i], v_l2_w[s][i], l2_weights_cnt[s][i], p.fc2_lr, smax, sclip);
            float wd = TDLEAF_WEIGHT_DECAY * p.fc2_lr * l2_weights_f32[s][i];
            l2_weights_f32[s][i] -= dw + wd;
            if (l2_weights_f32[s][i] >  127.0f) l2_weights_f32[s][i] =  127.0f;
            if (l2_weights_f32[s][i] < -127.0f) l2_weights_f32[s][i] = -127.0f;
            l2_weights_cnt[s][i]++;
        }
    if (grad_l2_b[s] != 0.0f) {
        float dw = nnue_adam_step(grad_l2_b[s], m_l2_b[s], v_l2_b[s], l2_bias_cnt[s], p.fc_bias_lr, smax, sclip);
        l2_bias_f32[s] -= dw;
        l2_bias_cnt[s]++;
    }
}

// FT weight + PSQT Adam for the dirty rows rows[lo..hi) (mirrors the serial
// FT-row loop).  The caller partitions the dirty-row LIST (not the feature-index
// space) so work is balanced even when dirty rows cluster by king-bucket.
// Clears ft_dirty and appends handled rows to `applied`.
static void nnue_apply_ft_rows(const int *rows, int lo, int hi, const NNUEApplyParams &p,
                               std::vector<int> &applied,
                               float &smax_ft, uint64_t &sclip_ft,
                               float &smax_psqt, uint64_t &sclip_psqt)
{
    for (int k = lo; k < hi; k++) {
        int fi = rows[k];
        float    *fw  = ft_weights_f32 + (size_t)fi * NNUE_HALF_DIMS;
        float    *gw  = grad_ft_w      + (size_t)fi * NNUE_HALF_DIMS;
        uint32_t *cnt = ft_weights_cnt + (size_t)fi * NNUE_HALF_DIMS;
        if (v_ft_w) {
            // Per-weight bias correction -- see the serial path for why.
            uint16_t *vs = ft_w_vsamples + (size_t)fi * NNUE_HALF_DIMS;
            float *vw = v_ft_w + (size_t)fi * NNUE_HALF_DIMS;
            for (int d = 0; d < NNUE_HALF_DIMS; d++)
                if (gw[d] != 0.0f) {
                    vw[d] = TDLEAF_ADAM_BETA2 * vw[d] + (1.0f - TDLEAF_ADAM_BETA2) * gw[d] * gw[d];
                    const uint32_t eff = (uint32_t)vs[d] + 1;
                    if (vs[d] != 0xFFFF) vs[d]++;
                    float sv   = sqrtf(vw[d] / nnue_bc2(eff)) + TDLEAF_ADAM_EPS;
                    float step = gw[d] / sv;
                    step_sum_ft += fabsf(step); step_n_ft++;
                    step = clip_adam_step(step, smax_ft, sclip_ft);
                    float dw = p.ft_lr * step;
                    float wd = TDLEAF_WEIGHT_DECAY * p.ft_lr * fw[d];
                    fw[d] -= dw + wd;
                    cnt[d]++;
                    gw[d] = 0.0f;
                }
        }
        {
            float    *pw   = psqt_weights_f32 + (size_t)fi * NNUE_PSQT_BKTS;
            float    *gpw  = grad_psqt_w      + (size_t)fi * NNUE_PSQT_BKTS;
            uint32_t *pcnt = psqt_weights_cnt + (size_t)fi * NNUE_PSQT_BKTS;
            for (int b = 0; b < NNUE_PSQT_BKTS; b++)
                if (gpw[b] != 0.0f && m_psqt_w && v_psqt_w) {
                    size_t vi = (size_t)fi * NNUE_PSQT_BKTS + b;
                    float dw = nnue_adam_step(gpw[b], m_psqt_w[vi], v_psqt_w[vi], pcnt[b], p.psqt_lr, smax_psqt, sclip_psqt);
                    pw[b] -= dw;
                    pcnt[b]++;
                    gpw[b] = 0.0f;
                }
        }
        ft_dirty[fi] = false;
        applied.push_back(fi);
    }
}

// FT bias Adam (all dims; mirrors the serial FT-bias loop).  Serial and cheap.
static void nnue_apply_ft_bias(const NNUEApplyParams &p, float &smax, uint64_t &sclip)
{
    for (int d = 0; d < NNUE_HALF_DIMS; d++) {
        if (grad_ft_bias[d] == 0.0f) continue;
        float dw = nnue_adam_step(grad_ft_bias[d], m_ft_bias[d], v_ft_bias[d], ft_bias_cnt[d], p.ft_bias_lr, smax, sclip);
        ft_biases_f32[d] -= dw;
        ft_bias_cnt[d]++;
        grad_ft_bias[d] = 0.0f;
        ft_biases[d] = (int16_t)std::max(-32767.0f, std::min(32767.0f, roundf(ft_biases_f32[d])));
    }
}

// ===========================================================================
// Sparse online updates (learner only, all off by default).
//
// The question (docs/TRAINING.md "Sparse online updates"): does an online step
// that applies only its most ROBUST components -- a few strong "lessons" per
// batch, as a human takes one or two concepts from a game -- learn more per game
// than the full gradient step, which relies on repetition to cancel noise?
//
// Variant 1 (nnue_sparse_snr_keep = F): every touched weight's moments update
// as usual, but only the top fraction F of each section, ranked by the Adam
// signal-to-noise |m̂|/√v̂, is applied.  FT weights use RMSProp (no persisted
// first moment), so a session-only FT first moment is kept purely for this
// score; the FT step itself is the usual g/√v̂.
//
// Variant 2 (nnue_sparse_agree = tau): each game accumulates into a scratch
// buffer; at game end each weight's gradient SIGN is counted, then the game
// merges into the batch sum.  At apply only weights with
// |#pos − #neg| >= tau × denominator move (an AND-mask, Parascandolo et al.
// 2020).  Denominator: games in the batch (strict: a weight must be pushed
// the same way by a tau share of ALL games), or max(touching games, N).
//
// Variant 1z (nnue_sparse_z = K): apply only weights whose score |m̂|/√v̂ beats
// pure noise at the K-sigma level (two-sided normal tail erfc(K/√2)), judged
// against the noise distribution AT THAT WEIGHT'S UPDATE COUNT -- the score of
// zero-mean iid gradients is far wider after 10 updates than after 10,000.  The
// thresholds come from a fixed-seed simulation of the engine's own bias-corrected
// Adam score at learner start (sparse_build_ztab).  The score it tests is taken
// on SESSION-LOCAL moments (sparse_ss: m, v and an update count, all zero at
// learner start), not on Adam's persisted ones: a chain leg starts from an
// offline-trained state whose v is 40-120x below the online gradient scale in
// the dense sections (measured 2026-11-15), which inflated the persisted-moment
// score for the first ~1000 steps of every session and made a noise test
// meaningless there.  The applied step is still plain Adam.  The --sparse-snr
// percentile keeps its original score (|Adam step|; FT: session m over the
// persisted v), so earlier runs stay reproducible.  Measured 2026-11-15: in the
// dense sections (FC, FT biases) the score distribution IS the noise
// distribution, so a percentile cut there selects noise; PSQT carries real
// excess, in rows with tens to hundreds of updates.
//
// Soft shrinkage (nnue_sparse_shrink = Z0): instead of a hard cutoff, every
// step that passes the other masks is SCALED by w = max(0, 1 - (Z0/z)^2), z the
// weight's session score in noise-sigma units for its update count (z = 3 x
// score / the count's 3-sigma noise threshold; score/0.229 in steady state).
// Z0 = 1 is the positive-part James-Stein factor: z = 2 -> 0.75, 3 -> 0.89,
// z <= Z0 -> 0.  Motivation (2026-11-30): a hard 2-sigma mask cost a YOUNG net
// ~80 Elo per 100k games against dense updates (its signal is broad and weak
// per weight), while on the mature net it turned a -10 online phase into +17.
// Shrinkage keeps weak-but-real signal partially and suppresses noise.  Weight
// decay is scaled by the same w.  Fewer than SPARSE_Z_MIN_N session updates -> 0.
//
// All set = all tests must pass.  Masked weights still update m, v and count
// (so a lesson that keeps recurring passes later) but receive no step and no
// weight decay.  Every section uses the same rule: FC0/FC1/FC2 weights, the
// three FC bias sets, FT weights, FT biases, PSQT.
// ===========================================================================
float nnue_sparse_snr_keep  = 0.0f;
float nnue_sparse_agree     = 0.0f;
int   nnue_sparse_agree_min = 0;
float nnue_sparse_z         = 0.0f;
float nnue_sparse_shrink    = 0.0f;

bool nnue_sparse_active()
{
    return nnue_sparse_snr_keep > 0.0f || nnue_sparse_agree > 0.0f || nnue_sparse_z > 0.0f
        || nnue_sparse_shrink > 0.0f;
}

// Noise thresholds by update count: ztab[n] = the score that iid zero-mean
// gradients exceed with probability erfc(K/√2) after n updates (n = 1..ZTAB_N;
// beyond that the last entry -- v's bias correction has long converged).
// Built for the run's K and, for telemetry, for K = 2 and 3.
static const int ZTAB_N = 2048;
static std::vector<float> sparse_ztab_k, sparse_ztab_2, sparse_ztab_3;
static inline float sparse_zthr(const std::vector<float> &tab, uint32_t eff)
{
    return tab[eff < 1 ? 1 : (eff > (uint32_t)ZTAB_N ? ZTAB_N : eff)];
}
static void sparse_build_ztab()
{
    if (!sparse_ztab_2.empty()) return;
    const int T = 100000;                        // trials; the K=3 tail holds ~270
    std::mt19937_64 rng(20261115);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> m(T, 0.0f), v(T, 0.0f), sc(T);
    const double ks[3] = { 2.0, 3.0, nnue_sparse_z > 0.0f ? (double)nnue_sparse_z : 3.0 };
    std::vector<float> *tabs[3] = { &sparse_ztab_2, &sparse_ztab_3, &sparse_ztab_k };
    size_t qi[3];
    for (int j = 0; j < 3; j++) {
        tabs[j]->assign(ZTAB_N + 1, 0.0f);
        double tail = erfc(ks[j] / sqrt(2.0));
        qi[j] = (size_t)std::min((double)(T - 1), std::ceil((1.0 - tail) * T));
    }
    for (int n = 1; n <= ZTAB_N; n++) {
        // Same score as nnue_adam_step: bias-corrected m̂/√v̂, bc1 skipped from 60.
        const float bc1 = (n >= 60) ? 1.0f : 1.0f - powf(TDLEAF_ADAM_BETA1, (float)n);
        const float bc2 = 1.0f - powf(TDLEAF_ADAM_BETA2, (float)n);
        for (int t = 0; t < T; t++) {
            float g = nd(rng);
            m[t] = TDLEAF_ADAM_BETA1 * m[t] + (1.0f - TDLEAF_ADAM_BETA1) * g;
            v[t] = TDLEAF_ADAM_BETA2 * v[t] + (1.0f - TDLEAF_ADAM_BETA2) * g * g;
            sc[t] = fabsf(m[t] / bc1) / (sqrtf(v[t] / bc2) + TDLEAF_ADAM_EPS);
        }
        for (int j = 0; j < 3; j++) {
            std::nth_element(sc.begin(), sc.begin() + qi[j], sc.end());
            (*tabs[j])[n] = sc[qi[j]];
        }
    }
    fprintf(stderr, "sparse: noise thresholds (K=%.2g) at 1/10/60/300/2048 updates: "
                    "%.3f %.3f %.3f %.3f %.3f\n", ks[2],
            sparse_ztab_k[1], sparse_ztab_k[10], sparse_ztab_k[60], sparse_ztab_k[300],
            sparse_ztab_k[ZTAB_N]);
}

struct SparseSigns { int16_t *net = nullptr; uint16_t *touch = nullptr; size_t n = 0; };
enum { SP_FC0W, SP_FC0B, SP_FC1W, SP_FC1B, SP_FC2W, SP_FC2B, SP_FTW, SP_FTB, SP_PSQT, SP_N };
static const char *SPARSE_NAMES[SP_N] = { "fc0w", "fc0b", "fc1w", "fc1b", "fc2w", "fc2b",
                                          "ftw", "ftb", "psqt" };
static SparseSigns  sparse_sg[SP_N];
static int          sparse_batch_games = 0;     // games merged since the last apply
static NNUEGradBuf *sparse_game_buf    = nullptr;
static float       *sparse_m_ft        = nullptr; // session-only FT first moment (variant 1)
static uint64_t     sparse_touched[SP_N] = {}, sparse_kept[SP_N] = {};
// Session-local scoring moments, one set per section (see the header): zeroed at
// learner start and updated with the same raw gradient Adam sees, so the score
// is exactly the quantity the noise table simulates.  n saturates at 65535
// (the table stops at ZTAB_N anyway).  FT: ~230 MB, allocated on first use.
struct SparseSess { float *m = nullptr, *v = nullptr; uint16_t *n = nullptr; };
static SparseSess sparse_ss[SP_N];
static float sparse_bc1_tab[60];
static size_t sparse_sec_size(int s)
{
    switch (s) {
    case SP_FC0W: return (size_t)NNUE_LAYER_STACKS * NNUE_L0_SIZE * NNUE_L0_INPUT;
    case SP_FC0B: return (size_t)NNUE_LAYER_STACKS * NNUE_L0_SIZE;
    case SP_FC1W: return (size_t)NNUE_LAYER_STACKS * NNUE_L1_SIZE * NNUE_L1_PADDED;
    case SP_FC1B: return (size_t)NNUE_LAYER_STACKS * NNUE_L1_SIZE;
    case SP_FC2W: return (size_t)NNUE_LAYER_STACKS * NNUE_L2_PADDED;
    case SP_FC2B: return (size_t)NNUE_LAYER_STACKS;
    case SP_FTW:  return (size_t)NNUE_FT_INPUTS * NNUE_HALF_DIMS;
    case SP_FTB:  return (size_t)NNUE_HALF_DIMS;
    default:      return (size_t)NNUE_FT_INPUTS * NNUE_PSQT_BKTS;   // SP_PSQT
    }
}
static void sparse_alloc_sess()
{
    if (sparse_ss[0].m) return;
    nnue_init_bc2_table();
    for (int t = 0; t < 60; t++)
        sparse_bc1_tab[t] = (t == 0) ? 1.0f : 1.0f - powf(TDLEAF_ADAM_BETA1, (float)t);
    for (int s = 0; s < SP_N; s++) {
        size_t n = sparse_sec_size(s);
        sparse_ss[s].m = new float[n]();
        sparse_ss[s].v = new float[n]();
        sparse_ss[s].n = new uint16_t[n]();
    }
}
static inline float sparse_sess_score(int sec, size_t i, float g, uint32_t &cnt)
{
    SparseSess &ss = sparse_ss[sec];
    ss.m[i] = TDLEAF_ADAM_BETA1 * ss.m[i] + (1.0f - TDLEAF_ADAM_BETA1) * g;
    ss.v[i] = TDLEAF_ADAM_BETA2 * ss.v[i] + (1.0f - TDLEAF_ADAM_BETA2) * g * g;
    if (ss.n[i] != 0xFFFF) ss.n[i]++;
    cnt = ss.n[i];
    const float bc1 = (cnt >= 60) ? 1.0f : sparse_bc1_tab[cnt];
    return fabsf(ss.m[i] / bc1) / (sqrtf(ss.v[i] / nnue_bc2(cnt)) + TDLEAF_ADAM_EPS);
}

// Score telemetry over each report window: count beating noise at 2 and 3 sigma
// (count-aware), and for the sparse row sections a split by update count.
static uint64_t     sparse_z2[SP_N] = {}, sparse_z3[SP_N] = {};
enum { SPC_LO, SPC_MID, SPC_HI, SPC_N };          // < 60, 60..2047, >= 2048 session updates
static uint64_t     sparse_cls_n[SP_N][SPC_N] = {}, sparse_cls_z3[SP_N][SPC_N] = {};
static std::vector<float> sparse_last_scores[SP_N];   // one step's scores, for quantiles
// A weight needs this many session updates before the noise test can pass it:
// after one update the session score is exactly 1 whatever the gradient
// (m̂ = g, v̂ = g²), and the first few are near-degenerate.  At 10 the K=3
// threshold is 0.84.
static const uint32_t SPARSE_Z_MIN_N = 10;
static inline void sparse_score_tel(int sec, float sc, uint32_t eff)
{
    const bool ok = eff >= SPARSE_Z_MIN_N;
    bool z3 = ok && sc >= sparse_zthr(sparse_ztab_3, eff);
    sparse_z2[sec] += ok && sc >= sparse_zthr(sparse_ztab_2, eff);
    sparse_z3[sec] += z3;
    int c = eff < 60 ? SPC_LO : (eff < (uint32_t)ZTAB_N ? SPC_MID : SPC_HI);
    sparse_cls_n[sec][c]++; sparse_cls_z3[sec][c] += z3;
}
static double sparse_wsum[SP_N] = {};          // shrink: summed step scale, per window
// Step scale under --sparse-shrink (1 when it is off).
static inline float sparse_shrink_w(float sc, uint32_t n)
{
    if (nnue_sparse_shrink <= 0.0f) return 1.0f;
    if (n < SPARSE_Z_MIN_N) return 0.0f;
    const float z = 3.0f * sc / sparse_zthr(sparse_ztab_3, n);
    if (z <= nnue_sparse_shrink) return 0.0f;
    const float r = nnue_sparse_shrink / z;
    return 1.0f - r * r;
}
static inline bool sparse_z_ok(float sc, uint32_t eff)
{
    return nnue_sparse_z <= 0.0f || (eff >= SPARSE_Z_MIN_N && sc >= sparse_zthr(sparse_ztab_k, eff));
}
static int          sparse_apply_calls = 0;
static const int    SPARSE_REPORT_EVERY = 20;

static void sparse_alloc_signs()
{
    if (sparse_sg[0].net) return;
    const size_t n[SP_N] = {
        (size_t)NNUE_LAYER_STACKS * NNUE_L0_SIZE * NNUE_L0_INPUT, (size_t)NNUE_LAYER_STACKS * NNUE_L0_SIZE,
        (size_t)NNUE_LAYER_STACKS * NNUE_L1_SIZE * NNUE_L1_PADDED, (size_t)NNUE_LAYER_STACKS * NNUE_L1_SIZE,
        (size_t)NNUE_LAYER_STACKS * NNUE_L2_PADDED, (size_t)NNUE_LAYER_STACKS,
        (size_t)NNUE_FT_INPUTS * NNUE_HALF_DIMS, (size_t)NNUE_HALF_DIMS,
        (size_t)NNUE_FT_INPUTS * NNUE_PSQT_BKTS };
    for (int s = 0; s < SP_N; s++) {
        sparse_sg[s].n     = n[s];
        sparse_sg[s].net   = new int16_t[n[s]]();
        sparse_sg[s].touch = new uint16_t[n[s]]();
    }
}

static inline void sparse_count(SparseSigns &s, const float *g, size_t n, size_t off = 0)
{
    for (size_t i = 0; i < n; i++)
        if (g[i] != 0.0f) { s.touch[off + i]++; s.net[off + i] += (g[i] > 0.0f) ? 1 : -1; }
}

// ===========================================================================
// Gradient noise scale (learner --noise-scale; telemetry only, 2026-12-01).
//
// B_noise = tr(Σ) / |G|²  (McCandlish et al. 2018), G the expected per-GAME
// gradient and Σ its covariance across games.  It links the right step size to
// the gradient's signal-to-noise: SGD's optimum is ~ e_max / (1 + B_noise/B),
// B the batch (50 games).  The online-rate probes put the best --lr-scale at
// ~5 on a fresh net and ~0.02 on m260929 at 9M games; the question this
// answers is whether B_noise/B moves by the same ~200x.
//
// Each game accumulates into the per-game scratch buffer, so its gradient G_i
// is seen alone; per section we keep Σ_i |G_i|² over the batch, and at batch end
// (before clipping) the batch sum S.  With a = mean |G_i|², b = |S/B|²:
//     E a = |G|² + tr(Σ),   E b = |G|² + tr(Σ)/B
//     tr(Σ) ≈ (a - b) B/(B-1),   |G|² ≈ (B b - a)/(B-1)
// Both are summed over a window of NOISE_REPORT_EVERY batches and B_noise is the
// ratio of the sums (far less noisy than averaging per-batch ratios).  Raw
// gradient space, per section (the ratio is scale-free within a section).
// Per-game buffering changes the floating-point order of the batch sum, so a
// run with this on is not bit-comparable to one without; measure at --lr-scale 0
// to keep the net fixed.
// ===========================================================================
bool nnue_noise_scale = false;
static const int NOISE_REPORT_EVERY = 20;
static double noise_game_sq[SP_N] = {};          // Σ_i |G_i|² this batch
static int    noise_games = 0;                   // games in this batch
static double noise_trS[SP_N] = {}, noise_G2[SP_N] = {};   // window sums
static double noise_cum_trS[SP_N] = {}, noise_cum_G2[SP_N] = {};   // whole session
static double noise_Bsum = 0, noise_cum_Bsum = 0;   // Σ batch sizes (window, session)
static int    noise_batches = 0, noise_reports = 0;

// Per-section squared norm of a gradient buffer.  Worker buffers list their
// dirty FT rows; the global batch buffer is scanned by its ft_dirty flags.
static void gradbuf_sec_sumsq(const NNUEGradBuf *g, double out[SP_N])
{
    auto sq = [](const float *a, size_t n) { double t = 0; for (size_t i = 0; i < n; i++) t += (double)a[i] * a[i]; return t; };
    out[SP_FC0W] = sq(&g->grad_l0_w[0][0], sparse_sec_size(SP_FC0W));
    out[SP_FC0B] = sq(&g->grad_l0_b[0][0], sparse_sec_size(SP_FC0B));
    out[SP_FC1W] = sq(&g->grad_l1_w[0][0], sparse_sec_size(SP_FC1W));
    out[SP_FC1B] = sq(&g->grad_l1_b[0][0], sparse_sec_size(SP_FC1B));
    out[SP_FC2W] = sq(&g->grad_l2_w[0][0], sparse_sec_size(SP_FC2W));
    out[SP_FC2B] = sq(&g->grad_l2_b[0],    sparse_sec_size(SP_FC2B));
    out[SP_FTB]  = sq(g->grad_ft_bias, NNUE_HALF_DIMS);
    out[SP_FTW] = out[SP_PSQT] = 0;
    auto row = [&](int fi) {
        out[SP_FTW]  += sq(g->grad_ft_w   + (size_t)fi * NNUE_HALF_DIMS, NNUE_HALF_DIMS);
        out[SP_PSQT] += sq(g->grad_psqt_w + (size_t)fi * NNUE_PSQT_BKTS, NNUE_PSQT_BKTS);
    };
    if (g->dirty_list) { for (int k = 0; k < g->dirty_n; k++) row(g->dirty_list[k]); }
    else if (g->ft_dirty) { for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) if (g->ft_dirty[fi]) row(fi); }
}

void nnue_noise_batch_end()
{
    if (!nnue_noise_scale || noise_games < 2) { noise_games = 0; memset(noise_game_sq, 0, sizeof(noise_game_sq)); return; }
    double S2[SP_N];
    gradbuf_sec_sumsq(&g_grad, S2);
    const double B = noise_games;
    for (int s = 0; s < SP_N; s++) {
        double a = noise_game_sq[s] / B, b = S2[s] / (B * B);
        const double t = (a - b) * B / (B - 1.0), g = (B * b - a) / (B - 1.0);
        noise_trS[s] += t; noise_G2[s] += g;
        noise_cum_trS[s] += t; noise_cum_G2[s] += g;
    }
    noise_Bsum += B; noise_cum_Bsum += B;
    noise_games = 0; memset(noise_game_sq, 0, sizeof(noise_game_sq));
    if (++noise_batches % NOISE_REPORT_EVERY) return;
    // B_noise per section, as a multiple of the window's mean batch size; "neg"
    // = the |G|² estimate is <= 0 (noise swamps the signal: B_noise unbounded).
    // The window value is noisy on a mature net; "cum" is the whole session's,
    // the number to compare across nets.
    const double Bw = noise_Bsum / NOISE_REPORT_EVERY;
    const double Bc = noise_cum_Bsum / noise_batches;
    fprintf(stderr, "noise: B_noise/B over %d steps (to %d), mean B=%.1f:", NOISE_REPORT_EVERY,
            noise_batches, Bw);
    for (int s = 0; s < SP_N; s++) {
        if (noise_G2[s] > 0) fprintf(stderr, " %s %.3g", SPARSE_NAMES[s], noise_trS[s] / noise_G2[s] / Bw);
        else                 fprintf(stderr, " %s neg", SPARSE_NAMES[s]);
    }
    fprintf(stderr, "\nnoise: cum B_noise/B (%d steps):", noise_batches);
    for (int s = 0; s < SP_N; s++) {
        if (noise_cum_G2[s] > 0) fprintf(stderr, " %s %.3g", SPARSE_NAMES[s], noise_cum_trS[s] / noise_cum_G2[s] / Bc);
        else                     fprintf(stderr, " %s neg", SPARSE_NAMES[s]);
    }
    fprintf(stderr, "\nnoise: |G|^2 / tr(Sigma) per game:");
    for (int s = 0; s < SP_N; s++)
        fprintf(stderr, " %s %.3g/%.3g", SPARSE_NAMES[s], noise_G2[s] / NOISE_REPORT_EVERY,
                noise_trS[s] / NOISE_REPORT_EVERY);
    fprintf(stderr, "\n");
    memset(noise_trS, 0, sizeof(noise_trS)); memset(noise_G2, 0, sizeof(noise_G2));
    noise_Bsum = 0;
    noise_reports++;
}

NNUEGradBuf *nnue_sparse_game_buf()
{
    if (nnue_sparse_agree <= 0.0f && !nnue_noise_scale) return nullptr;
    if (!sparse_game_buf) sparse_game_buf = nnue_gradbuf_alloc();
    if (nnue_sparse_agree > 0.0f) sparse_alloc_signs();
    return sparse_game_buf;
}

void nnue_sparse_game_end()
{
    NNUEGradBuf *w = sparse_game_buf;
    if (!w) return;
    if (nnue_noise_scale) {
        double sq[SP_N];
        gradbuf_sec_sumsq(w, sq);
        for (int s = 0; s < SP_N; s++) noise_game_sq[s] += sq[s];
        noise_games++;
    }
    if (nnue_sparse_agree > 0.0f) {
    sparse_count(sparse_sg[SP_FC0W], &w->grad_l0_w[0][0], sparse_sg[SP_FC0W].n);
    sparse_count(sparse_sg[SP_FC0B], &w->grad_l0_b[0][0], sparse_sg[SP_FC0B].n);
    sparse_count(sparse_sg[SP_FC1W], &w->grad_l1_w[0][0], sparse_sg[SP_FC1W].n);
    sparse_count(sparse_sg[SP_FC1B], &w->grad_l1_b[0][0], sparse_sg[SP_FC1B].n);
    sparse_count(sparse_sg[SP_FC2W], &w->grad_l2_w[0][0], sparse_sg[SP_FC2W].n);
    sparse_count(sparse_sg[SP_FC2B], &w->grad_l2_b[0],    sparse_sg[SP_FC2B].n);
    sparse_count(sparse_sg[SP_FTB],  w->grad_ft_bias,      sparse_sg[SP_FTB].n);
    for (int k = 0; k < w->dirty_n; k++) {
        size_t fi = (size_t)w->dirty_list[k];
        sparse_count(sparse_sg[SP_FTW],  w->grad_ft_w   + fi * NNUE_HALF_DIMS, NNUE_HALF_DIMS, fi * NNUE_HALF_DIMS);
        sparse_count(sparse_sg[SP_PSQT], w->grad_psqt_w + fi * NNUE_PSQT_BKTS, NNUE_PSQT_BKTS, fi * NNUE_PSQT_BKTS);
    }
    }
    nnue_gradbuf_merge_dense(w);
    nnue_gradbuf_merge_ft_rows(w, 0, NNUE_FT_INPUTS);   // zeroes w's rows + flags
    nnue_gradbuf_clear(w);
    sparse_batch_games++;
}

// Threshold that keeps the top `keep` fraction of `sc` (scores are >= 0).
static float sparse_threshold(const std::vector<float> &sc, float keep)
{
    if (keep <= 0.0f || keep >= 1.0f || sc.empty()) return -1.0f;
    static std::vector<float> tmp;
    tmp = sc;
    size_t k = (size_t)((1.0 - (double)keep) * (double)tmp.size());
    if (k >= tmp.size()) k = tmp.size() - 1;
    std::nth_element(tmp.begin(), tmp.begin() + k, tmp.end());
    return tmp[k];
}

static inline bool sparse_agree_ok(int sec, size_t i)
{
    if (nnue_sparse_agree <= 0.0f) return true;
    const SparseSigns &s = sparse_sg[sec];
    int denom = (nnue_sparse_agree_min > 0) ? std::max((int)s.touch[i], nnue_sparse_agree_min)
                                            : std::max(sparse_batch_games, 1);
    return fabsf((float)s.net[i]) >= nnue_sparse_agree * (float)denom;
}

// One dense Adam section (FC weights/biases, FT biases, flattened over stacks).
// Pass 1 updates every touched weight's moments and keeps its step; pass 2
// applies only the steps that pass the masks.
static void sparse_dense_section(int sec, float *w, float *g, float *m, float *v, uint32_t *cnt,
                                 size_t n, float lr, bool decay, bool clamp127,
                                 float &smax, uint64_t &sclip)
{
    static std::vector<uint32_t> idx, zc;
    static std::vector<float> step, score, zs;
    idx.clear(); zc.clear(); step.clear(); score.clear(); zs.clear();
    for (size_t i = 0; i < n; i++) {
        if (g[i] == 0.0f) continue;
        uint32_t c;
        zs.push_back(sparse_sess_score(sec, i, g[i], c)); zc.push_back(c);
        float s = nnue_adam_step(g[i], m[i], v[i], cnt[i], 1.0f, smax, sclip);
        idx.push_back((uint32_t)i); step.push_back(s); score.push_back(fabsf(s));
        sparse_score_tel(sec, zs.back(), c);
        g[i] = 0.0f;
    }
    sparse_last_scores[sec] = zs;
    const float thr = sparse_threshold(score, nnue_sparse_snr_keep);
    for (size_t k = 0; k < idx.size(); k++) {
        size_t i = idx[k];
        cnt[i]++;
        sparse_touched[sec]++;
        if (score[k] < thr || !sparse_agree_ok(sec, i) || !sparse_z_ok(zs[k], zc[k])) continue;
        if (nnue_sparse_shrink > 0.0f) {
            // Soft variant: the whole update (step + decay) scaled by sw.
            const float sw = sparse_shrink_w(zs[k], zc[k]);
            if (sw <= 0.0f) continue;
            sparse_wsum[sec] += sw;
            float upd = lr * step[k] + (decay ? TDLEAF_WEIGHT_DECAY * lr * w[i] : 0.0f);
            w[i] -= sw * upd;
        } else {
            sparse_wsum[sec] += 1.0;
            // Written exactly as the dense path's statements (dw, then wd, then one
            // subtraction) so --sparse-snr 1.0 reproduces it to the ulp.
            float dw = lr * step[k];
            if (decay) {
                float wd = TDLEAF_WEIGHT_DECAY * lr * w[i];
                w[i] -= dw + wd;
            } else {
                w[i] -= dw;
            }
        }
        if (clamp127) {
            if (w[i] >  127.0f) w[i] =  127.0f;
            if (w[i] < -127.0f) w[i] = -127.0f;
        }
        sparse_kept[sec]++;
    }
}

static void nnue_apply_gradients_sparse(float lr_scale)
{
    NNUEApplyParams p = nnue_apply_compute_params(lr_scale);   // advances t_adam etc.
    sparse_build_ztab();                                         // once per session
    sparse_alloc_sess();

    // ---- FC layers: each section flattened over the 8 stacks --------------
    const size_t S = NNUE_LAYER_STACKS;
    sparse_dense_section(SP_FC0W, &l0_weights_f32[0][0], &grad_l0_w[0][0], &m_l0_w[0][0], &v_l0_w[0][0],
                         &l0_weights_cnt[0][0], S * NNUE_L0_SIZE * NNUE_L0_INPUT, p.fc_lr, true, true,
                         step_max_fc, step_clips_fc);
    sparse_dense_section(SP_FC0B, &l0_biases_f32[0][0], &grad_l0_b[0][0], &m_l0_b[0][0], &v_l0_b[0][0],
                         &l0_biases_cnt[0][0], S * NNUE_L0_SIZE, p.fc_bias_lr, false, false,
                         step_max_fc, step_clips_fc);
    sparse_dense_section(SP_FC1W, &l1_weights_f32[0][0], &grad_l1_w[0][0], &m_l1_w[0][0], &v_l1_w[0][0],
                         &l1_weights_cnt[0][0], S * NNUE_L1_SIZE * NNUE_L1_PADDED, p.fc1_lr, true, true,
                         step_max_fc, step_clips_fc);
    sparse_dense_section(SP_FC1B, &l1_biases_f32[0][0], &grad_l1_b[0][0], &m_l1_b[0][0], &v_l1_b[0][0],
                         &l1_biases_cnt[0][0], S * NNUE_L1_SIZE, p.fc_bias_lr, false, false,
                         step_max_fc, step_clips_fc);
    sparse_dense_section(SP_FC2W, &l2_weights_f32[0][0], &grad_l2_w[0][0], &m_l2_w[0][0], &v_l2_w[0][0],
                         &l2_weights_cnt[0][0], S * NNUE_L2_PADDED, p.fc2_lr, true, true,
                         step_max_fc, step_clips_fc);
    sparse_dense_section(SP_FC2B, &l2_bias_f32[0], &grad_l2_b[0], &m_l2_b[0], &v_l2_b[0],
                         &l2_bias_cnt[0], S, p.fc_bias_lr, false, false,
                         step_max_fc, step_clips_fc);

    // ---- FT weights (RMSProp) + PSQT (Adam), dirty rows only ---------------
    static std::vector<int> rows;
    static std::vector<size_t> fidx, pidx;
    static std::vector<uint32_t> fzc, pzc;
    static std::vector<float>  fstep, fscore, pstep, pscore, fzs, pzs;
    rows.clear(); fidx.clear(); fstep.clear(); fscore.clear(); fzc.clear(); fzs.clear();
    pidx.clear(); pstep.clear(); pscore.clear(); pzc.clear(); pzs.clear();
    g_applied_ft_rows.clear();
    // The FT score needs a first moment FT does not otherwise keep; allocated
    // under any sparse mode so FT is in the telemetry too.
    if (!sparse_m_ft && v_ft_w)
        sparse_m_ft = new float[(size_t)NNUE_FT_INPUTS * NNUE_HALF_DIMS]();
    if (ft_dirty) {
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
            if (!ft_dirty[fi]) continue;
            rows.push_back(fi);
            const size_t base = (size_t)fi * NNUE_HALF_DIMS;
            float *gw = grad_ft_w + base;
            if (v_ft_w) {
                uint16_t *vs = ft_w_vsamples + base;
                float    *vw = v_ft_w + base;
                for (int d = 0; d < NNUE_HALF_DIMS; d++) {
                    if (gw[d] == 0.0f) continue;
                    // Same per-weight RMSProp as the dense path (see there).
                    vw[d] = TDLEAF_ADAM_BETA2 * vw[d] + (1.0f - TDLEAF_ADAM_BETA2) * gw[d] * gw[d];
                    const uint32_t eff = (uint32_t)vs[d] + 1;
                    if (vs[d] != 0xFFFF) vs[d]++;
                    float sv   = sqrtf(vw[d] / nnue_bc2(eff)) + TDLEAF_ADAM_EPS;
                    float step = gw[d] / sv;
                    step_sum_ft += fabsf(step); step_n_ft++;
                    step = clip_adam_step(step, step_max_ft, step_clips_ft);
                    float sc = 0.0f;
                    if (sparse_m_ft) {
                        // Score = |m̂|/√v̂ on a SESSION first moment; bias-corrected
                        // by v's sample count, so a warm row's m reads low for its
                        // first ~10 session touches (rare rows rank lower).
                        float &m = sparse_m_ft[base + d];
                        m = TDLEAF_ADAM_BETA1 * m + (1.0f - TDLEAF_ADAM_BETA1) * gw[d];
                        float bc1 = (eff >= 60) ? 1.0f : 1.0f - powf(TDLEAF_ADAM_BETA1, (float)eff);
                        sc = fabsf(m / bc1) / sv;
                    }
                    fidx.push_back(base + d); fstep.push_back(step); fscore.push_back(sc);
                    uint32_t c;
                    fzs.push_back(sparse_sess_score(SP_FTW, base + d, gw[d], c)); fzc.push_back(c);
                    sparse_score_tel(SP_FTW, fzs.back(), c);
                    gw[d] = 0.0f;
                }
            }
            float    *gpw  = grad_psqt_w      + (size_t)fi * NNUE_PSQT_BKTS;
            uint32_t *pcnt = psqt_weights_cnt + (size_t)fi * NNUE_PSQT_BKTS;
            for (int b = 0; b < NNUE_PSQT_BKTS; b++) {
                if (gpw[b] == 0.0f || !m_psqt_w || !v_psqt_w) continue;
                size_t vi = (size_t)fi * NNUE_PSQT_BKTS + b;
                uint32_t c;
                pzs.push_back(sparse_sess_score(SP_PSQT, vi, gpw[b], c)); pzc.push_back(c);
                float s = nnue_adam_step(gpw[b], m_psqt_w[vi], v_psqt_w[vi], pcnt[b], 1.0f,
                                         step_max_psqt, step_clips_psqt);
                pidx.push_back(vi); pstep.push_back(s); pscore.push_back(fabsf(s));
                sparse_score_tel(SP_PSQT, pzs.back(), c);
                gpw[b] = 0.0f;
            }
        }
        sparse_last_scores[SP_FTW] = fzs;
        sparse_last_scores[SP_PSQT] = pzs;
        const float fthr = sparse_threshold(fscore, nnue_sparse_snr_keep);
        for (size_t k = 0; k < fidx.size(); k++) {
            size_t i = fidx[k];
            ft_weights_cnt[i]++;
            sparse_touched[SP_FTW]++;
            if (fscore[k] < fthr || !sparse_agree_ok(SP_FTW, i) || !sparse_z_ok(fzs[k], fzc[k])) continue;
            float *fw = ft_weights_f32 + i;
            if (nnue_sparse_shrink > 0.0f) {
                const float sw = sparse_shrink_w(fzs[k], fzc[k]);
                if (sw <= 0.0f) continue;
                sparse_wsum[SP_FTW] += sw;
                float upd = p.ft_lr * fstep[k] + TDLEAF_WEIGHT_DECAY * p.ft_lr * (*fw);
                *fw -= sw * upd;
            } else {
                sparse_wsum[SP_FTW] += 1.0;
                float dw = p.ft_lr * fstep[k];
                float wd = TDLEAF_WEIGHT_DECAY * p.ft_lr * (*fw);
                *fw -= dw + wd;
            }
            sparse_kept[SP_FTW]++;
        }
        const float pthr = sparse_threshold(pscore, nnue_sparse_snr_keep);
        for (size_t k = 0; k < pidx.size(); k++) {
            size_t i = pidx[k];
            psqt_weights_cnt[i]++;
            sparse_touched[SP_PSQT]++;
            if (pscore[k] < pthr || !sparse_agree_ok(SP_PSQT, i) || !sparse_z_ok(pzs[k], pzc[k])) continue;
            if (nnue_sparse_shrink > 0.0f) {
                const float sw = sparse_shrink_w(pzs[k], pzc[k]);
                if (sw <= 0.0f) continue;
                sparse_wsum[SP_PSQT] += sw;
                psqt_weights_f32[i] -= sw * (p.psqt_lr * pstep[k]);
            } else {
                sparse_wsum[SP_PSQT] += 1.0;
                float dw = p.psqt_lr * pstep[k];
                psqt_weights_f32[i] -= dw;
            }
            sparse_kept[SP_PSQT]++;
        }
        for (int fi : rows) {
            ft_dirty[fi] = false;
            g_applied_ft_rows.push_back(fi);
            if (sparse_sg[SP_FTW].net) {   // reset this row's sign counts
                memset(sparse_sg[SP_FTW].net   + (size_t)fi * NNUE_HALF_DIMS, 0, NNUE_HALF_DIMS * sizeof(int16_t));
                memset(sparse_sg[SP_FTW].touch + (size_t)fi * NNUE_HALF_DIMS, 0, NNUE_HALF_DIMS * sizeof(uint16_t));
                memset(sparse_sg[SP_PSQT].net   + (size_t)fi * NNUE_PSQT_BKTS, 0, NNUE_PSQT_BKTS * sizeof(int16_t));
                memset(sparse_sg[SP_PSQT].touch + (size_t)fi * NNUE_PSQT_BKTS, 0, NNUE_PSQT_BKTS * sizeof(uint16_t));
            }
        }
    }

    // ---- FT biases ---------------------------------------------------------
    sparse_dense_section(SP_FTB, ft_biases_f32, grad_ft_bias, m_ft_bias, v_ft_bias, ft_bias_cnt,
                         NNUE_HALF_DIMS, p.ft_bias_lr, false, false,
                         step_max_ft_bias, step_clips_ft_bias);
    for (int d = 0; d < NNUE_HALF_DIMS; d++)
        ft_biases[d] = (int16_t)std::max(-32767.0f, std::min(32767.0f, roundf(ft_biases_f32[d])));

    // ---- reset the dense sign counts; telemetry -----------------------------
    if (sparse_sg[0].net)
        for (int s = 0; s < SP_N; s++) {
            if (s == SP_FTW || s == SP_PSQT) continue;   // reset per dirty row above
            memset(sparse_sg[s].net,   0, sparse_sg[s].n * sizeof(int16_t));
            memset(sparse_sg[s].touch, 0, sparse_sg[s].n * sizeof(uint16_t));
        }
    sparse_batch_games = 0;

    // First step reported alone (early confirmation the masks bite), then
    // every SPARSE_REPORT_EVERY steps.
    if (++sparse_apply_calls == 1 || sparse_apply_calls % SPARSE_REPORT_EVERY == 0) {
        fprintf(stderr, "sparse: kept %% of touched (step %d):", sparse_apply_calls);
        for (int s = 0; s < SP_N; s++)
            fprintf(stderr, " %s %.1f", SPARSE_NAMES[s],
                    sparse_touched[s] ? 100.0 * (double)sparse_kept[s] / (double)sparse_touched[s] : 0.0);
        fprintf(stderr, "\n");
        if (nnue_sparse_shrink > 0.0f) {
            // Effective share of the dense step applied: sum of step scales /
            // touched (a kept weight at scale 0.5 counts half).
            fprintf(stderr, "sparse: shrink effective %% of touched (step %d):", sparse_apply_calls);
            for (int s = 0; s < SP_N; s++)
                fprintf(stderr, " %s %.1f", SPARSE_NAMES[s],
                        sparse_touched[s] ? 100.0 * sparse_wsum[s] / (double)sparse_touched[s] : 0.0);
            fprintf(stderr, "\n");
        }
        // Score profile: this step's median / p90 of |m̂|/√v̂, and the window's
        // share beating noise at 2σ / 3σ for its update count (noise alone:
        // 4.55% / 0.27%).  Row sections split by update count at 3σ.
        fprintf(stderr, "sparse: session score (step %d) median/p90, %%>2σ, %%>3σ [noise 4.55, 0.27]:",
                sparse_apply_calls);
        for (int s = 0; s < SP_N; s++) {
            std::vector<float> &v = sparse_last_scores[s];
            float med = 0.0f, p90 = 0.0f;
            if (!v.empty()) {
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); med = v[v.size() / 2];
                size_t k9 = (size_t)(0.9 * (double)(v.size() - 1));
                std::nth_element(v.begin(), v.begin() + k9, v.end()); p90 = v[k9];
            }
            double nt = (double)std::max<uint64_t>(sparse_touched[s], 1);
            fprintf(stderr, " %s %.2f/%.2f %.1f %.2f", SPARSE_NAMES[s], med, p90,
                    100.0 * sparse_z2[s] / nt, 100.0 * sparse_z3[s] / nt);
        }
        fprintf(stderr, "\n");
        for (int s : { (int)SP_FTW, (int)SP_PSQT }) {
            fprintf(stderr, "sparse: %s %%>3σ by session update count:", SPARSE_NAMES[s]);
            const char *cn[SPC_N] = { "<60", "60-2047", ">=2048" };
            for (int c = 0; c < SPC_N; c++)
                fprintf(stderr, " %s %.2f (n %llu)", cn[c],
                        sparse_cls_n[s][c] ? 100.0 * sparse_cls_z3[s][c] / sparse_cls_n[s][c] : 0.0,
                        (unsigned long long)sparse_cls_n[s][c]);
            fprintf(stderr, "\n");
        }
        memset(sparse_touched, 0, sizeof(sparse_touched));
        memset(sparse_kept,    0, sizeof(sparse_kept));
        memset(sparse_z2, 0, sizeof(sparse_z2));
        memset(sparse_wsum, 0, sizeof(sparse_wsum));
        memset(sparse_z3, 0, sizeof(sparse_z3));
        memset(sparse_cls_n, 0, sizeof(sparse_cls_n));
        memset(sparse_cls_z3, 0, sizeof(sparse_cls_z3));
    }
    nnue_emit_step_clip_telemetry();
}

// Parallel apply for the batch trainer.  `run(fn)` must execute fn(tid) for
// tid in [0, nthreads) and join.  Bit-identical to nnue_apply_gradients for the
// same input gradients (each weight's Adam is thread-independent; nthreads==1
// runs everything on tid 0).  The online path and --bt-threads 1 keep using the
// serial nnue_apply_gradients above.
void nnue_apply_gradients_parallel(float lr_scale, int nthreads,
        const std::function<void(const std::function<void(int)>&)> &run)
{
    NNUEApplyParams p = nnue_apply_compute_params(lr_scale);
    g_applied_ft_rows.clear();
    // Collect the dirty rows once (cheap bitmap scan) so FT-row work can be
    // partitioned by row COUNT — dirty rows cluster by king-bucket, so an
    // index-range split would badly imbalance the threads.
    static std::vector<int> dirty;   // reused across batches (serial call site)
    dirty.clear();
    if (ft_dirty)
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++)
            if (ft_dirty[fi]) dirty.push_back(fi);
    const int ndirty = (int)dirty.size();
    // Per-thread telemetry [fc, ft, _, psqt] and applied-row lists.
    std::vector<float>    tmax(nthreads * 4, 0.0f);
    std::vector<uint64_t> tclip(nthreads * 4, 0);
    std::vector<std::vector<int>> tapplied(nthreads);
    run([&](int tid) {
        float    *mx = &tmax[tid * 4];
        uint64_t *cl = &tclip[tid * 4];
        for (int s = tid; s < NNUE_LAYER_STACKS; s += nthreads)   // FC stacks, strided
            nnue_apply_fc_stack(s, p, mx[0], cl[0]);
        int lo = (int)((long)tid * ndirty / nthreads);            // FT rows, even by count
        int hi = (int)((long)(tid + 1) * ndirty / nthreads);
        nnue_apply_ft_rows(dirty.data(), lo, hi, p, tapplied[tid], mx[1], cl[1], mx[3], cl[3]);
    });
    // Serial tail: zero FC grads, FT bias, merge telemetry + applied rows.
    memset(grad_l0_w, 0, sizeof(grad_l0_w));
    memset(grad_l0_b, 0, sizeof(grad_l0_b));
    memset(grad_l1_w, 0, sizeof(grad_l1_w));
    memset(grad_l1_b, 0, sizeof(grad_l1_b));
    memset(grad_l2_w, 0, sizeof(grad_l2_w));
    memset(grad_l2_b, 0, sizeof(grad_l2_b));
    nnue_apply_ft_bias(p, step_max_ft_bias, step_clips_ft_bias);
    for (int t = 0; t < nthreads; t++) {
        if (tmax[t*4+0] > step_max_fc)   step_max_fc   = tmax[t*4+0];
        if (tmax[t*4+1] > step_max_ft)   step_max_ft   = tmax[t*4+1];
        if (tmax[t*4+3] > step_max_psqt) step_max_psqt = tmax[t*4+3];
        step_clips_fc   += tclip[t*4+0];
        step_clips_ft   += tclip[t*4+1];
        step_clips_psqt += tclip[t*4+3];
        for (int fi : tapplied[t]) g_applied_ft_rows.push_back(fi);
    }
    nnue_emit_step_clip_telemetry();
}

// ---------------------------------------------------------------------------
// nnue_requantize_fc — FP32 → int8/int16/int32 for the live inference arrays
//
// The FC-layer requantize (small) and a single-FT-row requantize are factored
// out so nnue_requantize_fc_applied() can re-quantize just the rows the last
// Adam step touched — see g_applied_ft_rows.  The full version below re-rounds
// every FT row and is used after load / init (all rows changed).
// ---------------------------------------------------------------------------
static void nnue_requantize_fc_layers()
{
    // Weights are stored at raw int8/int32 scale, so requantise by simply
    // rounding — no multiplication by q_scale or b_scale needed.
    for (int s = 0; s < NNUE_LAYER_STACKS; s++) {
        // FC0 weights: natural → vdotq layout
        for (int o = 0; o < NNUE_L0_SIZE; o++) {
            int ob = o / 4, k = o % 4;
            int64_t bq = (int64_t)roundf(l0_biases_f32[s][o]);
            l0_biases[s][o] = (int32_t)((bq < -2147483647) ? -2147483647 :
                                         (bq >  2147483647) ?  2147483647 : bq);
            for (int i = 0; i < NNUE_L0_INPUT; i++) {
                int ib = i / 4, j = i % 4;
                int q = (int)roundf(l0_weights_f32[s][o * NNUE_L0_INPUT + i]);
                if (q < -127) q = -127; if (q > 127) q = 127;
                l0_weights[s][ib * 64 + ob * 16 + k * 4 + j] = (int8_t)q;
            }
        }
        // FC1 weights: natural → vdotq layout
        for (int o = 0; o < NNUE_L1_SIZE; o++) {
            int ob = o / 4, k = o % 4;
            int64_t bq = (int64_t)roundf(l1_biases_f32[s][o]);
            l1_biases[s][o] = (int32_t)((bq < -2147483647) ? -2147483647 :
                                          (bq >  2147483647) ?  2147483647 : bq);
            for (int i = 0; i < NNUE_L1_PADDED; i++) {
                int ib = i / 4, j = i % 4;
                int q = (int)roundf(l1_weights_f32[s][o * NNUE_L1_PADDED + i]);
                if (q < -127) q = -127; if (q > 127) q = 127;
                l1_weights[s][ib * 128 + ob * 16 + k * 4 + j] = (int8_t)q;
            }
        }
        // FC2 weights: natural layout (no reorder needed)
        int64_t bq = (int64_t)roundf(l2_bias_f32[s]);
        out_biases[s] = (int32_t)((bq < -2147483647) ? -2147483647 :
                                   (bq >  2147483647) ?  2147483647 : bq);
        for (int i = 0; i < NNUE_L2_PADDED; i++) {
            int q = (int)roundf(l2_weights_f32[s][i]);
            if (q < -127) q = -127; if (q > 127) q = 127;
            out_weights[s][i] = (int8_t)q;
        }
    }
}

// One FT/PSQT feature row: round float shadow → int16/int32 inference arrays.
static inline void nnue_requantize_ft_row(int fi)
{
    const float *fw = ft_weights_f32 + (size_t)fi * NNUE_HALF_DIMS;
    int16_t     *iw = ft_weights      + (size_t)fi * NNUE_HALF_DIMS;
    for (int d = 0; d < NNUE_HALF_DIMS; d++) {
        int v = (int)roundf(fw[d]);
        if (v < -32767) v = -32767;
        if (v >  32767) v =  32767;
        iw[d] = (int16_t)v;
    }
    const float *pw = psqt_weights_f32 + (size_t)fi * NNUE_PSQT_BKTS;
    int32_t     *ip = psqt_weights      + (size_t)fi * NNUE_PSQT_BKTS;
    for (int b = 0; b < NNUE_PSQT_BKTS; b++)
        ip[b] = (int32_t)roundf(pw[b]);
}

void nnue_requantize_fc()
{
    nnue_requantize_fc_layers();
    // FT/PSQT weights: round float → int16/int32 (all rows).
    if (ft_weights_f32)
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++)
            nnue_requantize_ft_row(fi);

    // Clear score hash — cached evaluations are now stale.
    if (score_table && SCORE_SIZE > 0)
        memset(score_table, 0, SCORE_SIZE * sizeof(score_rec));
}

// Targeted variant: re-quantize the FC layers plus only the FT/PSQT rows the
// most recent nnue_apply_gradients touched (g_applied_ft_rows).  Bit-identical
// to the full requantize — untouched rows already hold an int16 matching their
// FP32 shadow — but O(dirty) instead of O(22,528 rows), which is what makes the
// batch trainer's per-batch serial tail cheap.  Used by the batch trainer only;
// online/load/init paths use the full nnue_requantize_fc().
void nnue_requantize_fc_applied()
{
    nnue_requantize_fc_layers();
    if (ft_weights_f32)
        for (int fi : g_applied_ft_rows)
            nnue_requantize_ft_row(fi);

    if (score_table && SCORE_SIZE > 0)
        memset(score_table, 0, SCORE_SIZE * sizeof(score_rec));
}

// ---------------------------------------------------------------------------
// nnue_save_fc_weights / nnue_load_fc_weights — companion .tdleaf.bin file
//
// Version 6 layout (current):
//   magic(4) + version(4)
//   8 stacks × FC block (same as v2):
//     FC0 biases:  float32[L0_SIZE]            × TDLEAF_SCALE  (64 B)
//                  uint32_t counts[L0_SIZE]                     (64 B)
//     FC0 weights: float32[L0_SIZE*L0_INPUT]   × TDLEAF_SCALE  (65536 B, natural layout)
//                  uint32_t counts[L0_SIZE*L0_INPUT]            (65536 B)
//     FC1 biases:  float32[L1_SIZE]            × TDLEAF_SCALE  (128 B)
//                  uint32_t counts[L1_SIZE]                     (128 B)
//     FC1 weights: float32[L1_SIZE*L1_PADDED]  × TDLEAF_SCALE  (4096 B, natural layout)
//                  uint32_t counts[L1_SIZE*L1_PADDED]           (4096 B)
//     FC2 bias:    float32[1]                  × TDLEAF_SCALE  (4 B)
//                  uint32_t count[1]                            (4 B)
//     FC2 weights: float32[L2_PADDED]          × TDLEAF_SCALE  (128 B)
//                  uint32_t counts[L2_PADDED]                   (128 B)
//   Sparse FT/PSQT section (new in v3):
//     n_ft_rows(4): number of feature rows with any update history
//     For each dirty row (8,260 bytes each):
//       fi(4): feature index in [0, FT_INPUTS)
//       float32[HALF_DIMS] × TDLEAF_SCALE: FT weights           (4096 B)
//       uint32_t[HALF_DIMS]: FT update counts                    (4096 B)
//       float32[PSQT_BKTS] × TDLEAF_SCALE: PSQT weights         (32 B)
//       uint32_t[PSQT_BKTS]: PSQT update counts                  (32 B)
//
// TDLEAF_SCALE = 128: stores w_f32 × 128 so sub-integer drift survives sessions.
// On load, divide by TDLEAF_SCALE to restore w_f32 exactly.
//
// Version 4 additions:
//   FT bias section (appended after sparse FT/PSQT rows):
//     float32[HALF_DIMS] × TDLEAF_SCALE: FT bias values         (4096 B)
//     uint32_t[HALF_DIMS]: FT bias update counts                 (4096 B)
//
// Version 5 additions:
//   Dense piece value section (appended after FT biases):
//     float32[6][PSQT_BKTS] × TDLEAF_SCALE: piece values        (192 B)
//     uint32_t[6][PSQT_BKTS]: update counts                      (192 B)
//
// Version 6 additions:
//   Adam v (second-moment) section — persists gradient scale across sessions.
//   (Legacy multi-writer builds max-merged v_file/v_local on save; the single
//   writer now writes the in-memory v directly.)  Historically: conservative
//   and safe for concurrent training instances.
//     uint32_t t_adam                                              (4 B)
//     8 stacks × FC v block (raw float32, no TDLEAF_SCALE):
//       float32[L0_SIZE]            v_l0_b                        (64 B)
//       float32[L0_SIZE*L0_INPUT]   v_l0_w                        (65536 B)
//       float32[L1_SIZE]            v_l1_b                        (128 B)
//       float32[L1_SIZE*L1_PADDED]  v_l1_w                        (4096 B)
//       float32[1]                  v_l2_b                        (4 B)
//       float32[L2_PADDED]          v_l2_w                        (128 B)
//     float32[HALF_DIMS]            v_ft_bias                     (4096 B)
//     float32[6][PSQT_BKTS]        v_piece_val                   (192 B)
//     uint32_t n_psqt_v_rows: count of dirty PSQT rows           (4 B)
//     For each dirty row:
//       uint32_t fi                                               (4 B)
//       float32[PSQT_BKTS]         v_psqt                        (32 B)
//   Total v section: ~563 KB (FC) + 4 KB (FT bias) + sparse PSQT
//   FT weight v (~92 MB) is NOT persisted — too large, and FT updates
//   are sparse enough that v barely converges before process restart.
//
// Version 7 additions:
//   Adam m (first-moment / momentum) section — persists gradient direction
//   across sessions.  (Legacy multi-writer builds averaged (m_file+m_local)/2 on
//   save; the single writer now writes the in-memory m directly.)  FT weight m
//   not applicable (RMSProp, no m).
//   8 stacks × FC m block (raw float32, signed):
//       float32[L0_SIZE]            m_l0_b                        (64 B)
//       float32[L0_SIZE*L0_INPUT]   m_l0_w                        (65536 B)
//       float32[L1_SIZE]            m_l1_b                        (128 B)
//       float32[L1_SIZE*L1_PADDED]  m_l1_w                        (4096 B)
//       float32[1]                  m_l2_b                        (4 B)
//       float32[L2_PADDED]          m_l2_w                        (128 B)
//     float32[HALF_DIMS]            m_ft_bias                     (4096 B)
//     float32[6][PSQT_BKTS]        m_piece_val                   (192 B)
//     uint32_t n_psqt_m_rows: count of dirty PSQT rows           (4 B)
//     For each dirty row:
//       uint32_t fi                                               (4 B)
//       float32[PSQT_BKTS]         m_psqt                        (32 B)
//   Total m section: ~563 KB (FC) + 4 KB (FT bias) + sparse PSQT (~1.5 MB)
//
// Version 8 additions (current):
//   Sparse FT v (second-moment) section — persists v_ft_w for feature rows
//   where v is non-zero (i.e. where gradient updates have actually occurred
//   in the current session).  CRITICAL: only non-zero rows are saved.  If a
//   dirty row has v=0 (e.g. first session from a v7 file, before any Adam
//   step touches that row), saving it as "warmed" would produce bc2_warm≈1
//   with v=0, giving sv≈ε and steps ~10,000× LR — catastrophic.
//   (Legacy multi-writer max-merged this per element, same as FC v.)
//   On load, ft_v_warmed[fi] is set to true for restored rows so the RMSProp
//   update uses t_adam (not t_ft_session) for bc2, since the saved v is
//   already calibrated against t_adam steps.
//     uint32_t n_ft_v_rows: count of rows with non-zero v (4 B)
//     For each row:
//       uint32_t fi                                               (4 B)
//       float32[HALF_DIMS]          v_ft                          (4096 B)
//   Total FT v section: 4 + n_dirty × 4100 B (e.g. 5 MB for 1250 dirty rows)
//
// Version 5 (legacy): FC + FT/PSQT + FT biases + piece values, no Adam v/m.
// Version 4 (legacy): FC + FT/PSQT + FT biases, no piece values.
// Version 3 (legacy): FC + sparse FT/PSQT, no FT bias section.
// Version 2 (legacy): FC block only, no FT/PSQT section.
// Version 1 (legacy): int32 biases + int8 weights, no counts.
//
// Version 10 additions (current):
//   Source-.nnue content fingerprint — prevents accidentally pairing a
//   .tdleaf.bin with a different .nnue than the one it was trained against.
//   Layout: header is now
//     magic(4) + version(4) + nnue_content_hash(4) + [rest unchanged]
//   nnue_content_hash is FNV-1a over the .nnue's FT weight bytes, computed
//   at load/init time (see nnue_update_content_hash() in nnue.cpp).
//   On load: reject the file if the stored hash does not match the loaded .nnue.
//   (Legacy multi-writer builds also re-checked the hash during the save-time
//   merge-read; with the merge gone, the load-time check is the guard.)
//   v5–v9 files have no hash and are accepted without a check; saving promotes
//   them to v10 with the current .nnue's hash.
//
// Version 11 (legacy): added persisted PSQT init slot-means (11×PSQT_BKTS
//   floats) for the old gauge-anchoring recenter step.
//
// Version 12 additions (current): pure-PSQT — the dense piece_val channel and
//   the gauge machinery were removed.  The DROPPED sections are:
//     - the piece_val weight section (float32[6] + uint32[6], v5+)
//     - piece_val v inside the Adam v section (float32[6], v6+)
//     - piece_val m inside the Adam m section (float32[6], v7+)
//     - the v11 PSQT init slot-means block (11×PSQT_BKTS floats)
//   The writer emits v12 only.  The loader still accepts v2–v11: it reads and
//   discards the dropped bytes to stay aligned, then upgrades to v12 on save.
// ---------------------------------------------------------------------------
static const float    TDLEAF_SCALE   = 128.0f;
static const uint32_t TDLEAF_MAGIC   = 0x544D4C46u; // "TMLF"
static const uint32_t TDLEAF_VERSION = 12u;

// ---------------------------------------------------------------------------
// tdleaf_acquire_lock / tdleaf_release_lock
//
// Advisory file lock using a companion "<path>.lock" file so that locking
// survives atomic rename() of the main .tdleaf.bin.
//   how = LOCK_EX (exclusive write) or LOCK_SH (shared read)
// Returns the lock fd on success, -1 on failure.
// ---------------------------------------------------------------------------
// Returns lock fd on success, -2 if lock is busy (EWOULDBLOCK, caller should skip),
// or -1 on a real error.
static int tdleaf_acquire_lock(const char *path, int how)
{
    char lock_path[FILENAME_MAX];
    snprintf(lock_path, sizeof(lock_path), "%s.lock", path);
    int fd = open(lock_path, O_RDWR | O_CREAT, 0644);
    if (fd < 0) {
        fprintf(stderr, "TDLeaf: cannot open lock file %s\n", lock_path);
        return -1;
    }
    if (flock(fd, how) != 0) {
        int err = errno;
        close(fd);
        if (err == EWOULDBLOCK)
            return -2;  // lock held by another process — caller decides what to do
        fprintf(stderr, "TDLeaf: flock failed on %s\n", lock_path);
        return -1;
    }
    return fd;
}
static void tdleaf_release_lock(int fd) { if (fd >= 0) close(fd); }

// Counts saves skipped because the lock was held.  The full current state lives
// in memory and is written whole on the next successful save, so a skip loses
// nothing — it just defers this checkpoint.
static uint64_t tdleaf_save_skip_count = 0;

bool nnue_save_fc_weights(const char *path)
{
    // ---- Acquire the write lock (non-blocking) -------------------------
    // The learner is the sole writer, so the lock is uncontended in normal use;
    // it is kept as a cheap guard against an accidental second concurrent writer.
    // If somehow held, skip this checkpoint — the next save writes the full state.
    int lock_fd = tdleaf_acquire_lock(path, LOCK_EX | LOCK_NB);
    if (lock_fd == -2) {
        tdleaf_save_skip_count++;
        fprintf(stderr, "TDLeaf: lock busy — deferring save (deferred: %llu)\n",
                (unsigned long long)tdleaf_save_skip_count);
        return true;  // not an error; the full state is written next time
    }
    if (lock_fd < 0) {
        fprintf(stderr, "TDLeaf: cannot acquire exclusive lock for %s\n", path);
        return false;
    }

    // Scratch buffer for section-level bulk I/O (sized to the largest FC section,
    // L0_SIZE × L0_INPUT floats).
    static float    io_buf_f[NNUE_L0_SIZE * NNUE_L0_INPUT];

    // Single writer (learner): the in-memory shadows / counts / Adam v,m already
    // hold the current trained state (maintained by the apply path), so we write
    // them directly — no re-read / delta-merge.

    // ---- Write content to a temp file, then atomically rename ----------
    char tmp_path[FILENAME_MAX];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    FILE *f = fopen(tmp_path, "wb");
    if (!f) {
        fprintf(stderr, "TDLeaf: cannot write temp file %s\n", tmp_path);
        tdleaf_release_lock(lock_fd);
        return false;
    }
    setvbuf(f, nullptr, _IOFBF, 4u << 20);
    // Scale a section into the scratch buffer, then write it in one call.
    auto write_scaled = [&](const float *src, int n) {
        for (int i = 0; i < n; i++) io_buf_f[i] = src[i] * TDLEAF_SCALE;
        fwrite(io_buf_f, sizeof(float), n, f);
    };
    fwrite(&TDLEAF_MAGIC,   4, 1, f);
    fwrite(&TDLEAF_VERSION, 4, 1, f);
    // v10+: content fingerprint of the source .nnue, for load-time pairing check.
    fwrite(&nnue_content_hash, 4, 1, f);
    for (int s = 0; s < NNUE_LAYER_STACKS; s++) {
        // FC0 biases
        write_scaled(l0_biases_f32[s], NNUE_L0_SIZE);
        fwrite(l0_biases_cnt[s], sizeof(uint32_t), NNUE_L0_SIZE, f);
        // FC0 weights (natural output-major layout: o * L0_INPUT + i)
        write_scaled(l0_weights_f32[s], NNUE_L0_SIZE * NNUE_L0_INPUT);
        fwrite(l0_weights_cnt[s], sizeof(uint32_t), NNUE_L0_SIZE * NNUE_L0_INPUT, f);
        // FC1 biases
        write_scaled(l1_biases_f32[s], NNUE_L1_SIZE);
        fwrite(l1_biases_cnt[s], sizeof(uint32_t), NNUE_L1_SIZE, f);
        // FC1 weights (natural output-major layout: o * L1_PADDED + i)
        write_scaled(l1_weights_f32[s], NNUE_L1_SIZE * NNUE_L1_PADDED);
        fwrite(l1_weights_cnt[s], sizeof(uint32_t), NNUE_L1_SIZE * NNUE_L1_PADDED, f);
        // FC2 bias
        write_scaled(&l2_bias_f32[s], 1);
        fwrite(&l2_bias_cnt[s], sizeof(uint32_t), 1, f);
        // FC2 weights
        write_scaled(l2_weights_f32[s], NNUE_L2_PADDED);
        fwrite(l2_weights_cnt[s], sizeof(uint32_t), NNUE_L2_PADDED, f);
    }

    // Sparse FT/PSQT section (v3).
    // A feature row is "dirty" if any ft or psqt update count is non-zero.
    // Compute the flag once per row and reuse it in the three later loops
    // that previously rescanned the full count arrays (~92 MB per pass).
    static uint8_t row_dirty[NNUE_FT_INPUTS];
    uint32_t n_ft_rows = 0;
    if (ft_weights_f32) {
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
            const uint32_t *wc = ft_weights_cnt   + (size_t)fi * NNUE_HALF_DIMS;
            const uint32_t *pc = psqt_weights_cnt + (size_t)fi * NNUE_PSQT_BKTS;
            bool dirty = false;
            for (int d = 0; d < NNUE_HALF_DIMS && !dirty; d++) dirty = (wc[d] != 0);
            for (int b = 0; b < NNUE_PSQT_BKTS && !dirty; b++) dirty = (pc[b] != 0);
            row_dirty[fi] = (uint8_t)dirty;
            if (dirty) n_ft_rows++;
        }
    } else {
        memset(row_dirty, 0, sizeof(row_dirty));
    }
    fwrite(&n_ft_rows, sizeof(uint32_t), 1, f);

    if (ft_weights_f32) {
        float tmp_w[NNUE_HALF_DIMS];
        float tmp_p[NNUE_PSQT_BKTS];
        for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
            if (!row_dirty[fi]) continue;
            const uint32_t *wc = ft_weights_cnt   + (size_t)fi * NNUE_HALF_DIMS;
            const uint32_t *pc = psqt_weights_cnt + (size_t)fi * NNUE_PSQT_BKTS;

            uint32_t fi_u = (uint32_t)fi;
            fwrite(&fi_u, sizeof(uint32_t), 1, f);

            const float *fw = ft_weights_f32   + (size_t)fi * NNUE_HALF_DIMS;
            const float *pw = psqt_weights_f32 + (size_t)fi * NNUE_PSQT_BKTS;

            for (int d = 0; d < NNUE_HALF_DIMS;  d++) tmp_w[d] = fw[d] * TDLEAF_SCALE;
            fwrite(tmp_w, sizeof(float),    NNUE_HALF_DIMS,  f);
            fwrite(wc,    sizeof(uint32_t), NNUE_HALF_DIMS,  f);

            for (int b = 0; b < NNUE_PSQT_BKTS; b++) tmp_p[b] = pw[b] * TDLEAF_SCALE;
            fwrite(tmp_p, sizeof(float),    NNUE_PSQT_BKTS,  f);
            fwrite(pc,    sizeof(uint32_t), NNUE_PSQT_BKTS,  f);
        }
    }

    // FT bias section (v4+): float32[HALF_DIMS] × TDLEAF_SCALE + uint32_t[HALF_DIMS] counts.
    {
        float tmp_b[NNUE_HALF_DIMS];
        for (int d = 0; d < NNUE_HALF_DIMS; d++) tmp_b[d] = ft_biases_f32[d] * TDLEAF_SCALE;
        fwrite(tmp_b,       sizeof(float),    NNUE_HALF_DIMS, f);
        fwrite(ft_bias_cnt, sizeof(uint32_t), NNUE_HALF_DIMS, f);
    }


    // Adam v section (v6+): t_adam + FC v + FT bias v + sparse PSQT v.
    // Raw float32 (no TDLEAF_SCALE — v values are always non-negative and can be
    // large; scaling would lose precision without benefit).
    fwrite(&t_adam, sizeof(uint32_t), 1, f);
    for (int s = 0; s < NNUE_LAYER_STACKS; s++) {
        fwrite(v_l0_b[s], sizeof(float), NNUE_L0_SIZE, f);
        fwrite(v_l0_w[s], sizeof(float), NNUE_L0_SIZE * NNUE_L0_INPUT, f);
        fwrite(v_l1_b[s], sizeof(float), NNUE_L1_SIZE, f);
        fwrite(v_l1_w[s], sizeof(float), NNUE_L1_SIZE * NNUE_L1_PADDED, f);
        fwrite(&v_l2_b[s], sizeof(float), 1, f);
        fwrite(v_l2_w[s], sizeof(float), NNUE_L2_PADDED, f);
    }
    fwrite(v_ft_bias, sizeof(float), NNUE_HALF_DIMS, f);
    // Sparse PSQT v: write v for each dirty row (same dirty-row set as weights).
    {
        uint32_t n_pv_rows = v_psqt_w ? n_ft_rows : 0u;
        fwrite(&n_pv_rows, sizeof(uint32_t), 1, f);
        if (v_psqt_w) {
            for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
                if (!row_dirty[fi]) continue;
                uint32_t fi_u = (uint32_t)fi;
                fwrite(&fi_u, sizeof(uint32_t), 1, f);
                fwrite(v_psqt_w + (size_t)fi * NNUE_PSQT_BKTS, sizeof(float), NNUE_PSQT_BKTS, f);
            }
        }
    }

    // Adam m section (v7): FC m + FT bias m + sparse PSQT m.
    // Raw float32 (signed; m can be positive or negative).
    for (int s = 0; s < NNUE_LAYER_STACKS; s++) {
        fwrite(m_l0_b[s], sizeof(float), NNUE_L0_SIZE, f);
        fwrite(m_l0_w[s], sizeof(float), NNUE_L0_SIZE * NNUE_L0_INPUT, f);
        fwrite(m_l1_b[s], sizeof(float), NNUE_L1_SIZE, f);
        fwrite(m_l1_w[s], sizeof(float), NNUE_L1_SIZE * NNUE_L1_PADDED, f);
        fwrite(&m_l2_b[s], sizeof(float), 1, f);
        fwrite(m_l2_w[s], sizeof(float), NNUE_L2_PADDED, f);
    }
    fwrite(m_ft_bias, sizeof(float), NNUE_HALF_DIMS, f);
    // Sparse PSQT m: same dirty rows as weights/v.
    {
        uint32_t n_pm_rows = m_psqt_w ? n_ft_rows : 0u;
        fwrite(&n_pm_rows, sizeof(uint32_t), 1, f);
        if (m_psqt_w) {
            for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
                if (!row_dirty[fi]) continue;
                uint32_t fi_u = (uint32_t)fi;
                fwrite(&fi_u, sizeof(uint32_t), 1, f);
                fwrite(m_psqt_w + (size_t)fi * NNUE_PSQT_BKTS, sizeof(float), NNUE_PSQT_BKTS, f);
            }
        }
    }

    // Sparse FT v section (v8): v_ft_w rows where v is non-zero.
    // IMPORTANT: only rows with at least one non-zero v dimension are saved.
    // Dirty rows with v=0 (e.g. first session from a v7 file — v was never
    // accumulated) must NOT be saved: on reload they would be marked warmed
    // (ft_v_warmed[fi]=true) but with v=0 and bc2_warm≈1, giving sv≈ε and
    // steps ~10,000× the intended LR, catastrophically corrupting FT weights.
    // Merge strategy: max(v_file, v_local) — same as FC v.
    {
        // Compute the non-zero flag once per row and reuse it in the write
        // loop (previously both loops scanned the full ~92 MB v_ft_w array).
        static uint8_t ftv_nonzero[NNUE_FT_INPUTS];
        uint32_t n_ft_v_rows = 0;
        if (v_ft_w) {
            for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
                const float *vw = v_ft_w + (size_t)fi * NNUE_HALF_DIMS;
                bool v_nonzero = false;
                for (int d = 0; d < NNUE_HALF_DIMS && !v_nonzero; d++)
                    v_nonzero = (vw[d] != 0.0f);
                ftv_nonzero[fi] = (uint8_t)v_nonzero;
                if (v_nonzero) n_ft_v_rows++;
            }
        }
        fwrite(&n_ft_v_rows, sizeof(uint32_t), 1, f);
        if (v_ft_w && n_ft_v_rows > 0) {
            for (int fi = 0; fi < NNUE_FT_INPUTS; fi++) {
                if (!ftv_nonzero[fi]) continue;
                uint32_t fi_u = (uint32_t)fi;
                fwrite(&fi_u, sizeof(uint32_t), 1, f);
                fwrite(v_ft_w + (size_t)fi * NNUE_HALF_DIMS, sizeof(float), NNUE_HALF_DIMS, f);
            }
        }
    }


    // ---- Verify the temp file is COMPLETE before installing it -----------
    // rename() is atomic, but atomicity only guarantees that whatever the temp
    // file contains gets installed — valid or not.  Renaming a short write over
    // the live state destroys the entire accumulated run (this file is the only
    // copy of a multi-million-game chain), and the caller would log success.
    //
    // ferror() reports any write error that occurred on the stream, so one
    // check covers every fwrite above.  fclose() is checked separately because
    // the 4 MB setvbuf buffer means most data is flushed there — ENOSPC on a
    // full disk typically surfaces at fclose, not at the fwrite calls.
    bool write_ok = (ferror(f) == 0);
    if (fclose(f) != 0) write_ok = false;
    if (!write_ok) {
        fprintf(stderr, "TDLeaf: write error on %s (disk full?) — live state at %s "
                        "left UNCHANGED\n", tmp_path, path);
        remove(tmp_path);
        tdleaf_release_lock(lock_fd);
        return false;
    }

    // Atomic rename: temp → final (replaces the old file in one syscall).
    if (rename(tmp_path, path) != 0) {
        fprintf(stderr, "TDLeaf: rename %s → %s failed\n", tmp_path, path);
        tdleaf_release_lock(lock_fd);
        return false;
    }

    tdleaf_release_lock(lock_fd);
    return true;
}

bool nnue_load_fc_weights(const char *path)
{
    // Acquire shared lock — allows concurrent reads but blocks writes.
    int lock_fd = tdleaf_acquire_lock(path, LOCK_SH);
    // Non-fatal if locking fails (e.g. first run before lock file exists); proceed.

    FILE *f = fopen(path, "rb");
    if (!f) { tdleaf_release_lock(lock_fd); return false; }
    setvbuf(f, nullptr, _IOFBF, 4u << 20);
    uint32_t magic = 0, version = 0;
    if (fread(&magic, 4, 1, f) != 1 || fread(&version, 4, 1, f) != 1) {
        fclose(f); tdleaf_release_lock(lock_fd); return false;
    }
    if (magic != TDLEAF_MAGIC) {
        fprintf(stderr, "TDLeaf: bad magic in %s\n", path);
        fclose(f); tdleaf_release_lock(lock_fd); return false;
    }

    // ---- Version 1: legacy int8/int32 format, no counts ----
    if (version == 1) {
        for (int s = 0; s < NNUE_LAYER_STACKS; s++) {
            if (fread(l0_biases[s],  sizeof(int32_t), NNUE_L0_SIZE, f) != (size_t)NNUE_L0_SIZE ||
                fread(l0_weights[s], sizeof(int8_t),  NNUE_L0_SIZE * NNUE_L0_INPUT, f)
                    != (size_t)(NNUE_L0_SIZE * NNUE_L0_INPUT) ||
                fread(l1_biases[s],  sizeof(int32_t), NNUE_L1_SIZE, f) != (size_t)NNUE_L1_SIZE ||
                fread(l1_weights[s], sizeof(int8_t),  NNUE_L1_SIZE * NNUE_L1_PADDED, f)
                    != (size_t)(NNUE_L1_SIZE * NNUE_L1_PADDED) ||
                fread(&out_biases[s],  sizeof(int32_t), 1, f) != 1 ||
                fread(out_weights[s],  sizeof(int8_t),  NNUE_L2_PADDED, f) != (size_t)NNUE_L2_PADDED) {
                fprintf(stderr, "TDLeaf: read error in %s (stack %d)\n", path, s);
                fclose(f); return false;
            }
        }
        fclose(f);
        tdleaf_release_lock(lock_fd);
        // Sync FP32 copies and zero counts (v1 has no count data).
        nnue_init_fp32_weights();
        snprintf(nnue_diag.tdleaf_summary, sizeof(nnue_diag.tdleaf_summary),
                 "TDLeaf: loaded v1 FC weights from %s (will upgrade to v2 on next save)", path);
        nnue_diag.tdleaf_loaded = true;
        strncpy(nnue_diag.tdleaf_path, path, sizeof(nnue_diag.tdleaf_path) - 1);
        return true;
    }

    // ---- Version 2 / 3 / 4 / 5 / 6 / 7 / 8 / 9 / 10: float32 × TDLEAF_SCALE + uint32 counts ----
    if (version != 2u && version != 3u && version != 4u && version != 5u && version != 6u && version != 7u && version != 8u && version != 9u && version != 10u && version != 11u && version != TDLEAF_VERSION) {
        fprintf(stderr, "TDLeaf: unsupported version %u in %s\n", version, path);
        fclose(f); tdleaf_release_lock(lock_fd); return false;
    }

    // ---- v10+: verify source-.nnue content fingerprint matches loaded .nnue ----
    // Prevents silently pairing trained weights with the wrong baseline network.
    // v5–v9 files predate this header and are accepted without a check; they
    // get promoted to v10 with the current .nnue's hash on the next save.
    if (version >= 10u) {
        uint32_t file_content_hash = 0;
        if (fread(&file_content_hash, 4, 1, f) != 1) {
            fprintf(stderr, "TDLeaf: short read on v%u content hash in %s\n", version, path);
            fclose(f); tdleaf_release_lock(lock_fd); return false;
        }
        if (file_content_hash != nnue_content_hash) {
            fprintf(stderr,
                    "TDLeaf: %s was trained against a different .nnue "
                    "(file hash=0x%08X, loaded .nnue hash=0x%08X).\n"
                    "        Refusing to load — move or rename the .tdleaf.bin, "
                    "or reload the matching .nnue.\n",
                    path, file_content_hash, nnue_content_hash);
            fclose(f); tdleaf_release_lock(lock_fd); return false;
        }
    } else {
        fprintf(stderr,
                "TDLeaf: %s is legacy v%u (no .nnue content hash); "
                "accepting — will upgrade to v%u on next save.\n",
                path, version, TDLEAF_VERSION);
    }

    bool ok = true;
    for (int s = 0; s < NNUE_LAYER_STACKS && ok; s++) {
        auto rf = [&](float *dst, int n) -> bool {
            float tmp;
            for (int i = 0; i < n; i++) {
                if (fread(&tmp, sizeof(float), 1, f) != 1) return false;
                dst[i] = tmp / TDLEAF_SCALE;
            }
            return true;
        };
        auto ru = [&](uint32_t *dst, int n) -> bool {
            return fread(dst, sizeof(uint32_t), n, f) == (size_t)n;
        };
        ok = rf(l0_biases_f32[s],  NNUE_L0_SIZE)                  &&
             ru(l0_biases_cnt[s],  NNUE_L0_SIZE)                  &&
             rf(l0_weights_f32[s], NNUE_L0_SIZE * NNUE_L0_INPUT)  &&
             ru(l0_weights_cnt[s], NNUE_L0_SIZE * NNUE_L0_INPUT)  &&
             rf(l1_biases_f32[s],  NNUE_L1_SIZE)                  &&
             ru(l1_biases_cnt[s],  NNUE_L1_SIZE)                  &&
             rf(l1_weights_f32[s], NNUE_L1_SIZE * NNUE_L1_PADDED) &&
             ru(l1_weights_cnt[s], NNUE_L1_SIZE * NNUE_L1_PADDED) &&
             rf(&l2_bias_f32[s],   1)                             &&
             ru(&l2_bias_cnt[s],   1)                             &&
             rf(l2_weights_f32[s], NNUE_L2_PADDED)                &&
             ru(l2_weights_cnt[s], NNUE_L2_PADDED);
    }

    // Sparse FT/PSQT section (v3+).
    int n_ft_loaded = 0;
    if (ok && (version >= 3u) && ft_weights_f32) {
        uint32_t n_ft_rows = 0;
        if (fread(&n_ft_rows, sizeof(uint32_t), 1, f) != 1) { ok = false; }
        float tmp_w[NNUE_HALF_DIMS];
        float tmp_p[NNUE_PSQT_BKTS];
        for (uint32_t k = 0; k < n_ft_rows && ok; k++) {
            uint32_t fi;
            if (fread(&fi, sizeof(uint32_t), 1, f) != 1 || fi >= (uint32_t)NNUE_FT_INPUTS)
                { ok = false; break; }

            float    *fw = ft_weights_f32   + (size_t)fi * NNUE_HALF_DIMS;
            uint32_t *wc = ft_weights_cnt   + (size_t)fi * NNUE_HALF_DIMS;
            float    *pw = psqt_weights_f32 + (size_t)fi * NNUE_PSQT_BKTS;
            uint32_t *pc = psqt_weights_cnt + (size_t)fi * NNUE_PSQT_BKTS;

            if (fread(tmp_w, sizeof(float), NNUE_HALF_DIMS, f) != (size_t)NNUE_HALF_DIMS)
                { ok = false; break; }
            for (int d = 0; d < NNUE_HALF_DIMS; d++) fw[d] = tmp_w[d] / TDLEAF_SCALE;
            if (fread(wc, sizeof(uint32_t), NNUE_HALF_DIMS, f) != (size_t)NNUE_HALF_DIMS)
                { ok = false; break; }

            if (fread(tmp_p, sizeof(float), NNUE_PSQT_BKTS, f) != (size_t)NNUE_PSQT_BKTS)
                { ok = false; break; }
            for (int b = 0; b < NNUE_PSQT_BKTS; b++) pw[b] = tmp_p[b] / TDLEAF_SCALE;
            if (fread(pc, sizeof(uint32_t), NNUE_PSQT_BKTS, f) != (size_t)NNUE_PSQT_BKTS)
                { ok = false; break; }

            n_ft_loaded++;
        }
    }

    // FT bias section (v4+).
    if (ok && version >= 4u) {
        float tmp_b[NNUE_HALF_DIMS];
        uint32_t tmp_bc[NNUE_HALF_DIMS];
        if (fread(tmp_b,  sizeof(float),    NNUE_HALF_DIMS, f) == (size_t)NNUE_HALF_DIMS &&
            fread(tmp_bc, sizeof(uint32_t), NNUE_HALF_DIMS, f) == (size_t)NNUE_HALF_DIMS) {
            for (int d = 0; d < NNUE_HALF_DIMS; d++) {
                ft_biases_f32[d] = tmp_b[d] / TDLEAF_SCALE;
                ft_biases[d]     = (int16_t)std::max(-32767.0f,
                                            std::min( 32767.0f, roundf(ft_biases_f32[d])));
                ft_bias_cnt[d]   = tmp_bc[d];
            }
        } else {
            ok = false;
        }
    }

    // Dense piece value section (v5-v11 only; removed in v12).
    // Read and discard to stay byte-aligned when loading an older file.
    if (ok && version >= 5u && version <= 11u) {
        if (version >= 9u) {
            float tmp_pv[6]; uint32_t tmp_pvc[6];
            if (fread(tmp_pv,  sizeof(float),    6, f) != 6 ||
                fread(tmp_pvc, sizeof(uint32_t), 6, f) != 6) ok = false;
        } else {
            float tmp_pv[6][NNUE_PSQT_BKTS]; uint32_t tmp_pvc[6][NNUE_PSQT_BKTS];
            if (fread(tmp_pv,  sizeof(float),    6*NNUE_PSQT_BKTS, f) != (size_t)(6*NNUE_PSQT_BKTS) ||
                fread(tmp_pvc, sizeof(uint32_t), 6*NNUE_PSQT_BKTS, f) != (size_t)(6*NNUE_PSQT_BKTS)) ok = false;
        }
    }

    // Adam v section (v6+): restore gradient scale from file.
    bool adam_v_loaded = false;
    if (ok && version >= 6u) {
        uint32_t file_t;
        if (fread(&file_t, sizeof(uint32_t), 1, f) == 1) {
            t_adam = file_t;
            auto rf = [&](float *dst, int n) -> bool {
                return fread(dst, sizeof(float), n, f) == (size_t)n;
            };
            bool vok = true;
            for (int s = 0; s < NNUE_LAYER_STACKS && vok; s++) {
                vok = rf(v_l0_b[s], NNUE_L0_SIZE)
                   && rf(v_l0_w[s], NNUE_L0_SIZE * NNUE_L0_INPUT)
                   && rf(v_l1_b[s], NNUE_L1_SIZE)
                   && rf(v_l1_w[s], NNUE_L1_SIZE * NNUE_L1_PADDED)
                   && rf(&v_l2_b[s], 1)
                   && rf(v_l2_w[s], NNUE_L2_PADDED);
            }
            if (vok) vok = rf(v_ft_bias, NNUE_HALF_DIMS);
            // piece_val v (v6-v11 only; removed in v12) — read and discard.
            if (vok && version <= 11u) {
                int n_pv = (version >= 9u) ? 6 : 6 * NNUE_PSQT_BKTS;
                float tmp[6 * NNUE_PSQT_BKTS];
                vok = rf(tmp, n_pv);
            }
            // Sparse PSQT v.
            uint32_t n_pv_rows = 0;
            if (vok && fread(&n_pv_rows, sizeof(uint32_t), 1, f) == 1 && v_psqt_w) {
                for (uint32_t k = 0; k < n_pv_rows; k++) {
                    uint32_t fi;
                    if (fread(&fi, sizeof(uint32_t), 1, f) != 1 ||
                        fi >= (uint32_t)NNUE_FT_INPUTS) break;
                    float *vp = v_psqt_w + (size_t)fi * NNUE_PSQT_BKTS;
                    if (fread(vp, sizeof(float), NNUE_PSQT_BKTS, f) != (size_t)NNUE_PSQT_BKTS)
                        break;
                }
            }
            if (vok) adam_v_loaded = true;
            // Non-fatal if v section is truncated — we just start with v=0 for
            // the missing entries (same as loading a v5/v6 file).
        }
    }

    // Adam m section (v7+): restore momentum from file.
    bool adam_m_loaded = false;
    if (ok && version >= 7u) {
        auto rf = [&](float *dst, int n) -> bool {
            return fread(dst, sizeof(float), n, f) == (size_t)n;
        };
        bool mok = true;
        for (int s = 0; s < NNUE_LAYER_STACKS && mok; s++) {
            mok = rf(m_l0_b[s], NNUE_L0_SIZE)
               && rf(m_l0_w[s], NNUE_L0_SIZE * NNUE_L0_INPUT)
               && rf(m_l1_b[s], NNUE_L1_SIZE)
               && rf(m_l1_w[s], NNUE_L1_SIZE * NNUE_L1_PADDED)
               && rf(&m_l2_b[s], 1)
               && rf(m_l2_w[s], NNUE_L2_PADDED);
        }
        if (mok) mok = rf(m_ft_bias, NNUE_HALF_DIMS);
        // piece_val m (v7-v11 only; removed in v12) — read and discard.
        if (mok && version <= 11u) {
            int n_pm = (version >= 9u) ? 6 : 6 * NNUE_PSQT_BKTS;
            float tmp[6 * NNUE_PSQT_BKTS];
            mok = rf(tmp, n_pm);
        }
        // Sparse PSQT m.
        uint32_t n_pm_rows = 0;
        if (mok && fread(&n_pm_rows, sizeof(uint32_t), 1, f) == 1 && m_psqt_w) {
            for (uint32_t k = 0; k < n_pm_rows; k++) {
                uint32_t fi;
                if (fread(&fi, sizeof(uint32_t), 1, f) != 1 ||
                    fi >= (uint32_t)NNUE_FT_INPUTS) break;
                float *mp = m_psqt_w + (size_t)fi * NNUE_PSQT_BKTS;
                if (fread(mp, sizeof(float), NNUE_PSQT_BKTS, f) != (size_t)NNUE_PSQT_BKTS)
                    break;
            }
        }
        if (mok) adam_m_loaded = true;
        // Non-fatal if m section is truncated — missing entries stay at 0.
    }

    // Sparse FT v section (v8+): restore v_ft_w from disk and mark rows as warmed.
    int n_ft_v_loaded = 0;
    if (ok && version >= 8u && v_ft_w) {
        uint32_t n_ftv_rows = 0;
        if (fread(&n_ftv_rows, sizeof(uint32_t), 1, f) == 1) {
            for (uint32_t k = 0; k < n_ftv_rows; k++) {
                uint32_t fi;
                if (fread(&fi, sizeof(uint32_t), 1, f) != 1 ||
                    fi >= (uint32_t)NNUE_FT_INPUTS) break;
                float *vw = v_ft_w + (size_t)fi * NNUE_HALF_DIMS;
                if (fread(vw, sizeof(float), NNUE_HALF_DIMS, f)
                    != (size_t)NNUE_HALF_DIMS) break;
                if (ft_v_warmed) ft_v_warmed[fi] = true;
                // Seed v's per-DIM sample count from the restored v.  The
                // row-level warmed flag is not enough: a row is saved if ANY dim
                // has v != 0, so dims with v == 0 inside a saved row would
                // otherwise be corrected as if mature (bc2~1 against v~0 => step
                // pinned at the clip).  That is the residual the row-level guard
                // above cannot cover.
                if (ft_w_vsamples) {
                    const float *vrow = v_ft_w + (size_t)fi * NNUE_HALF_DIMS;
                    uint16_t *vsrow = ft_w_vsamples + (size_t)fi * NNUE_HALF_DIMS;
                    const uint32_t *crow = ft_weights_cnt + (size_t)fi * NNUE_HALF_DIMS;
                    for (int d = 0; d < NNUE_HALF_DIMS; d++)
                        vsrow[d] = (vrow[d] != 0.0f)
                                 ? (uint16_t)((crow[d] > 0xFFFFu) ? 0xFFFFu : crow[d])
                                 : 0;
                }
                n_ft_v_loaded++;
            }
        }
        // Non-fatal if FT v section is truncated; unloaded rows use t_ft_session bc2.
    }

    // v11 PSQT init slot-means block (removed in v12) — read and discard.
    if (ok && version == 11u) {
        float means[11][NNUE_PSQT_BKTS];
        (void)fread(means, sizeof(float), 11 * NNUE_PSQT_BKTS, f);
    }

    fclose(f);
    tdleaf_release_lock(lock_fd);
    if (!ok) {
        fprintf(stderr, "TDLeaf: read error in %s\n", path);
        return false;
    }
    memset(grad_l0_w, 0, sizeof(grad_l0_w));
    memset(grad_l0_b, 0, sizeof(grad_l0_b));
    memset(grad_l1_w, 0, sizeof(grad_l1_w));
    memset(grad_l1_b, 0, sizeof(grad_l1_b));
    memset(grad_l2_w, 0, sizeof(grad_l2_w));
    memset(grad_l2_b, 0, sizeof(grad_l2_b));
    memset(grad_ft_bias,    0, sizeof(grad_ft_bias));
    // ft_bias_cnt and ft_biases_f32 are populated from file in v4+; leave them.
    // For v2/v3 files, ft_biases_f32 was already initialised by nnue_init_fp32_weights.
    nnue_requantize_fc();

    if (version == TDLEAF_VERSION)
        snprintf(nnue_diag.tdleaf_summary, sizeof(nnue_diag.tdleaf_summary),
                 "TDLeaf: loaded v%u weights from %s (%d FT rows, %d FT-v rows, adam_v=%s, adam_m=%s, t_adam=%u, content_hash=0x%08X)",
                 TDLEAF_VERSION, path, n_ft_loaded, n_ft_v_loaded,
                 adam_v_loaded ? "yes" : "no", adam_m_loaded ? "yes" : "no", t_adam, nnue_content_hash);
    else if (version >= 5u)
        snprintf(nnue_diag.tdleaf_summary, sizeof(nnue_diag.tdleaf_summary),
                 "TDLeaf: loaded v%u weights from %s (%d FT rows, adam_v=%s, adam_m=%s, t_adam=%u, will upgrade to v%u on next save — piece_val/slot-mean fields discarded)",
                 version, path, n_ft_loaded,
                 adam_v_loaded ? "yes" : "no", adam_m_loaded ? "yes" : "no", t_adam, TDLEAF_VERSION);
    else if (version == 4u)
        snprintf(nnue_diag.tdleaf_summary, sizeof(nnue_diag.tdleaf_summary),
                 "TDLeaf: loaded v4 weights from %s (%d FT rows, will upgrade to v%u on next save)",
                 path, n_ft_loaded, TDLEAF_VERSION);
    else if (version == 3u)
        snprintf(nnue_diag.tdleaf_summary, sizeof(nnue_diag.tdleaf_summary),
                 "TDLeaf: loaded v3 weights from %s (%d FT rows, will upgrade to v%u on next save)",
                 path, n_ft_loaded, TDLEAF_VERSION);
    else
        snprintf(nnue_diag.tdleaf_summary, sizeof(nnue_diag.tdleaf_summary),
                 "TDLeaf: loaded v2 FC weights from %s (will upgrade to v%u on next save)", path, TDLEAF_VERSION);
    nnue_diag.tdleaf_loaded = true;
    strncpy(nnue_diag.tdleaf_path, path, sizeof(nnue_diag.tdleaf_path) - 1);
    return true;
}

// ---------------------------------------------------------------------------
// nnue_evaluate_acc_raw — evaluate from stored raw arrays (--refresh-scores)
// ---------------------------------------------------------------------------
int nnue_evaluate_acc_raw(const int16_t acc[2][NNUE_HALF_DIMS],
                           const int32_t psqt[2][NNUE_PSQT_BKTS],
                           int stm, int piece_count)
{
    NNUEAccumulator tmp;
    memcpy(tmp.acc[0],  acc[0],  NNUE_HALF_DIMS  * sizeof(int16_t));
    memcpy(tmp.acc[1],  acc[1],  NNUE_HALF_DIMS  * sizeof(int16_t));
    memcpy(tmp.psqt[0], psqt[0], NNUE_PSQT_BKTS * sizeof(int32_t));
    memcpy(tmp.psqt[1], psqt[1], NNUE_PSQT_BKTS * sizeof(int32_t));
    tmp.computed = true;
    return nnue_evaluate(tmp, stm, piece_count);
}

#endif // TDLEAF
