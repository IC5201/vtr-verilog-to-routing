/**
 * @file
 * @brief   ePlace / elfPlace analytical solver.
 *
 * See eplace_solver.h for the objective. The electrostatic model, the density
 * multipliers, the Wirelength smoothing schedule, and Nesterov's method follow
 * the open-source elfPlace implementation. The Timing and Routability terms are
 * penalty terms of our own: elfPlace adjusts those by net weighting and cell
 * inflation instead of putting them in the objective.
 */

#include "eplace_solver.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "PreClusterTimingManager.h"
#include "flat_placement_density_manager.h"
#include "globals.h"
#include "partial_placement.h"
#include "place_delay_model.h"
#include "primitive_vector.h"
#include "router_lookahead_constants.h"
#include "timing_info.h"
#include "vpr_error.h"
#include "vpr_types.h"
#include "vtr_assert.h"
#include "vtr_log.h"
#include "vtr_math.h"

namespace {

constexpr double kPi = 3.14159265358979323846;

double ClampDouble(double value, double lo, double hi) {
    return std::max(lo, std::min(hi, value));
}

size_t NearestPow2(double n) {
    if (n <= 2.0)
        return 2;
    double LogN = std::log2(n);
    double lo = std::floor(LogN);
    double hi = std::ceil(LogN);
    if (hi == lo)
        return size_t(1) << static_cast<size_t>(lo);
    if ((LogN - lo) < (hi - LogN))
        return size_t(1) << static_cast<size_t>(lo);
    return size_t(1) << static_cast<size_t>(hi);
}

// RISA wiring-distribution map: how much wire a net uses relative to its HPWL,
// as a function of the number of pins. Same table as elfPlace.
double RisaWireFactor(size_t NumPins) {
    if (NumPins <= 3)
        return 1.0;
    if (NumPins == 4)
        return 1.0828;
    if (NumPins == 5)
        return 1.1536;
    if (NumPins == 6)
        return 1.2206;
    if (NumPins == 7)
        return 1.2823;
    if (NumPins == 8)
        return 1.3385;
    if (NumPins == 9)
        return 1.3991;
    if (NumPins == 10)
        return 1.4493;
    if (NumPins <= 15)
        return 1.6899;
    if (NumPins <= 20)
        return 1.8924;
    if (NumPins <= 25)
        return 2.0743;
    if (NumPins <= 30)
        return 2.2334;
    if (NumPins <= 35)
        return 2.3892;
    if (NumPins <= 40)
        return 2.5356;
    if (NumPins <= 45)
        return 2.6625;
    return 2.7933;
}

double L1Of(const std::vector<double>& x, const std::vector<double>& y, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; i++)
        sum += std::abs(x[i]) + std::abs(y[i]);
    return sum;
}

double L2OfScalars(const std::vector<double>& values) {
    double sum = 0.0;
    for (double value : values)
        sum += value * value;
    return std::sqrt(sum);
}

// Integral of a piecewise-constant tile map over a rectangle, and the
// derivative of that Integral with respect to each edge of the rectangle.
// An edge that lies outside the die contributes nothing: the map is zero
// there, and moving the edge further out does not change the clipped Integral.
struct BoxDeriv {
    double Integral = 0.0;
    double DXl = 0.0;
    double DXh = 0.0;
    double DYl = 0.0;
    double DYh = 0.0;
};

double SampleVerticalEdge(const std::vector<double>& price,
                            int width,
                            int height,
                            double x,
                            double y0,
                            double y1) {
    if (!(x > 0.0 && x < static_cast<double>(width)))
        return 0.0;
    int ix = static_cast<int>(std::floor(x));
    ix = std::max(0, std::min(width - 1, ix));
    double a = std::max(y0, 0.0);
    double b = std::min(y1, static_cast<double>(height));
    if (b <= a)
        return 0.0;
    int iy0 = std::max(0, static_cast<int>(std::floor(a)));
    int iy1 = std::min(height - 1, static_cast<int>(std::floor(b - 1e-12)));
    double sum = 0.0;
    for (int iy = iy0; iy <= iy1; iy++) {
        double ov = std::min(b, iy + 1.0) - std::max(a, static_cast<double>(iy));
        if (ov > 0.0)
            sum += price[static_cast<size_t>(iy) * static_cast<size_t>(width) + static_cast<size_t>(ix)] * ov;
    }
    return sum;
}

double SampleHorizontalEdge(const std::vector<double>& price,
                              int width,
                              int height,
                              double y,
                              double x0,
                              double x1) {
    if (!(y > 0.0 && y < static_cast<double>(height)))
        return 0.0;
    int iy = static_cast<int>(std::floor(y));
    iy = std::max(0, std::min(height - 1, iy));
    double a = std::max(x0, 0.0);
    double b = std::min(x1, static_cast<double>(width));
    if (b <= a)
        return 0.0;
    int ix0 = std::max(0, static_cast<int>(std::floor(a)));
    int ix1 = std::min(width - 1, static_cast<int>(std::floor(b - 1e-12)));
    double sum = 0.0;
    for (int ix = ix0; ix <= ix1; ix++) {
        double ov = std::min(b, ix + 1.0) - std::max(a, static_cast<double>(ix));
        if (ov > 0.0)
            sum += price[static_cast<size_t>(iy) * static_cast<size_t>(width) + static_cast<size_t>(ix)] * ov;
    }
    return sum;
}

BoxDeriv IntegratePrice(const std::vector<double>& price,
                         int width,
                         int height,
                         double xl,
                         double xh,
                         double yl,
                         double yh) {
    BoxDeriv result;
    double cxl = std::max(xl, 0.0);
    double cxh = std::min(xh, static_cast<double>(width));
    double cyl = std::max(yl, 0.0);
    double cyh = std::min(yh, static_cast<double>(height));
    if (cxh > cxl && cyh > cyl) {
        int ix0 = std::max(0, static_cast<int>(std::floor(cxl)));
        int ix1 = std::min(width - 1, static_cast<int>(std::floor(cxh - 1e-12)));
        int iy0 = std::max(0, static_cast<int>(std::floor(cyl)));
        int iy1 = std::min(height - 1, static_cast<int>(std::floor(cyh - 1e-12)));
        for (int iy = iy0; iy <= iy1; iy++) {
            double yov = std::min(cyh, iy + 1.0) - std::max(cyl, static_cast<double>(iy));
            if (yov <= 0.0)
                continue;
            for (int ix = ix0; ix <= ix1; ix++) {
                double xov = std::min(cxh, ix + 1.0) - std::max(cxl, static_cast<double>(ix));
                if (xov <= 0.0)
                    continue;
                result.Integral += price[static_cast<size_t>(iy) * static_cast<size_t>(width) + static_cast<size_t>(ix)] * xov * yov;
            }
        }
    }
    // Inside the box is to the right of xl and to the left of xh.
    if (xl > 0.0 && xl < static_cast<double>(width))
        result.DXl = -SampleVerticalEdge(price, width, height, xl, yl, yh);
    if (xh > 0.0 && xh < static_cast<double>(width))
        result.DXh = SampleVerticalEdge(price, width, height, std::max(0.0, xh - 1e-9), yl, yh);
    if (yl > 0.0 && yl < static_cast<double>(height))
        result.DYl = -SampleHorizontalEdge(price, width, height, yl, xl, xh);
    if (yh > 0.0 && yh < static_cast<double>(height))
        result.DYh = SampleHorizontalEdge(price, width, height, std::max(0.0, yh - 1e-9), xl, xh);
    return result;
}

void AddBoxDemand(std::vector<double>& demand,
                    int width,
                    int height,
                    double xl,
                    double xh,
                    double yl,
                    double yh,
                    double density) {
    double cxl = std::max(xl, 0.0);
    double cxh = std::min(xh, static_cast<double>(width));
    double cyl = std::max(yl, 0.0);
    double cyh = std::min(yh, static_cast<double>(height));
    if (cxh <= cxl || cyh <= cyl || density == 0.0)
        return;
    int ix0 = std::max(0, static_cast<int>(std::floor(cxl)));
    int ix1 = std::min(width - 1, static_cast<int>(std::floor(cxh - 1e-12)));
    int iy0 = std::max(0, static_cast<int>(std::floor(cyl)));
    int iy1 = std::min(height - 1, static_cast<int>(std::floor(cyh - 1e-12)));
    for (int iy = iy0; iy <= iy1; iy++) {
        double yov = std::min(cyh, iy + 1.0) - std::max(cyl, static_cast<double>(iy));
        if (yov <= 0.0)
            continue;
        for (int ix = ix0; ix <= ix1; ix++) {
            double xov = std::min(cxh, ix + 1.0) - std::max(cxl, static_cast<double>(ix));
            if (xov <= 0.0)
                continue;
            demand[static_cast<size_t>(iy) * static_cast<size_t>(width) + static_cast<size_t>(ix)] += density * xov * yov;
        }
    }
}

} // namespace

EPlaceSolver::EPlaceSolver(const APNetlist& ApNetlist,
                           const DeviceGrid& DeviceGrid,
                           const AtomNetlist& AtomNetlist,
                           const PreClusterTimingManager& PreClusterTimingManager,
                           std::shared_ptr<PlaceDelayModel> PlaceDelayModel,
                           std::shared_ptr<FlatPlacementDensityManager> DensityManager,
                           float ApTimingTradeoff,
                           const t_ap_eplace_opts& EplaceOpts,
                           int LogVerbosity)
    : AnalyticalSolver(ApNetlist, AtomNetlist, DeviceGrid, ApTimingTradeoff, LogVerbosity)
    , PreClusterTimingManager_(PreClusterTimingManager)
    , PlaceDelayModel_(std::move(PlaceDelayModel))
    , DensityManager_(std::move(DensityManager))
    , WlModel_(EplaceOpts.wl_model)
    , BaseGammaCoeff_(EplaceOpts.gamma)
    , RoutabilityWeight_(EplaceOpts.routability_weight)
    , DieW_(static_cast<double>(device_grid_width_))
    , DieH_(static_cast<double>(device_grid_height_)) {
    if (device_grid_num_layers_ > 1) {
        VPR_FATAL_ERROR(VPR_ERROR_AP,
                        "The ePlace solver does not support multi-layer devices.");
    }
    if (DensityManager_ == nullptr) {
        VPR_FATAL_ERROR(VPR_ERROR_AP,
                        "The ePlace solver requires the flat-placement density manager.");
    }
    if (!(BaseGammaCoeff_ > 0.0)) {
        VPR_FATAL_ERROR(VPR_ERROR_AP,
                        "--ap_eplace_gamma must be positive (got %g).",
                        BaseGammaCoeff_);
    }
    if (RoutabilityWeight_ < 0.0) {
        VPR_FATAL_ERROR(VPR_ERROR_AP,
                        "--ap_eplace_routability_weight must be non-negative (got %g).",
                        RoutabilityWeight_);
    }

    PinTimingMult_.assign(netlist_.pins().size(), 1.0f);
    BlkNode_.assign(netlist_.blocks().size(), -1);

    BuildNodes();
    BuildGrid();
    BuildDensitySystems();

    // Fixed blocks come after the fillers so every variable node is contiguous.
    NumFixedNodes_ = FixedNodeBlk_.size();
    NumNodes_ = NumVarNodes_ + NumFixedNodes_;
    for (size_t i = 0; i < FixedNodeBlk_.size(); i++)
        BlkNode_[FixedNodeBlk_[i]] = static_cast<int>(NumVarNodes_ + i);

    BuildNets();
    BuildRoutingCapacity();

    auto ResizeNodes = [this](std::vector<double>& values) { values.assign(NumNodes_, 0.0); };
    ResizeNodes(X_);
    ResizeNodes(Y_);
    ResizeNodes(MajorX_);
    ResizeNodes(MajorY_);
    ResizeNodes(GradX_);
    ResizeNodes(GradY_);
    ResizeNodes(CandX_);
    ResizeNodes(CandY_);
    ResizeNodes(CandMajorX_);
    ResizeNodes(CandMajorY_);
    ResizeNodes(CandGradX_);
    ResizeNodes(CandGradY_);
    ResizeNodes(WlGradX_);
    ResizeNodes(WlGradY_);
    ResizeNodes(DensityGradX_);
    ResizeNodes(DensityGradY_);
    ResizeNodes(Precond_);
    ResizeNodes(WlPrecond_);

    size_t GridN = NumBinsX_ * NumBinsY_;
    Spectral_.assign(GridN, 0.0);
    SpectralTmp_.assign(GridN, 0.0);
    FieldXCoeff_.assign(GridN, 0.0);
    FieldYCoeff_.assign(GridN, 0.0);
    size_t LineN = std::max(NumBinsX_, NumBinsY_);
    LineIn_.assign(LineN, 0.0);
    LineOut_.assign(LineN, 0.0);
    OvXDens_.assign(NumBinsX_, 0.0);
    OvXForce_.assign(NumBinsX_, 0.0);
    OvYDens_.assign(NumBinsY_, 0.0);
    OvYForce_.assign(NumBinsY_, 0.0);
    ExpPosX_.assign(std::max(MaxNetDegree_, size_t(1)), 0.0);
    ExpNegX_.assign(ExpPosX_.size(), 0.0);
    ExpPosY_.assign(ExpPosX_.size(), 0.0);
    ExpNegY_.assign(ExpPosX_.size(), 0.0);
    BestOverflow_ = std::numeric_limits<double>::infinity();

    VTR_LOG("ePlace solver: %s wirelength, base gamma %g, routability weight %g\n",
            WlModel_ == e_ap_eplace_wl_model::LSE ? "LSE" : "WA",
            BaseGammaCoeff_,
            RoutabilityWeight_);
    VTR_LOG("\t%zu movable nodes, %zu fillers, %zu fixed nodes, %zu nets\n",
            NumMovableNodes_, NumFillerNodes_, NumFixedNodes_, NetId_.size());
    VTR_LOG("\tElectrostatic grid: %zu x %zu bins of %.3f x %.3f tiles\n",
            NumBinsX_, NumBinsY_, BinW_, BinH_);
    for (const DensitySystem& sys : Systems_) {
        VTR_LOG("\tDimension %s: movable mass %g, capacity scale %.3f, %zu blocks, %zu fillers\n",
                sys.Name.c_str(),
                sys.TotalMovableMass,
                sys.CapacityScale,
                sys.NumBlockInsts,
                sys.InstNode.size() - sys.NumBlockInsts);
    }
    if (Systems_.empty()) {
        VTR_LOG_WARN("ePlace found no primitive dimension with both mass and capacity. "
                     "The density penalty is disabled.\n");
    }
}

void EPlaceSolver::BuildNodes() {
    MovableNodeBlk_.clear();
    FixedNodeBlk_.clear();
    for (APBlockId BlkId : netlist_.blocks()) {
        if (netlist_.block_mobility(BlkId) == APBlockMobility::FIXED) {
            FixedNodeBlk_.push_back(BlkId);
        } else {
            BlkNode_[BlkId] = static_cast<int>(MovableNodeBlk_.size());
            MovableNodeBlk_.push_back(BlkId);
        }
    }
    NumMovableNodes_ = MovableNodeBlk_.size();
    NumVarNodes_ = NumMovableNodes_;
    NumNodes_ = NumMovableNodes_;
}

void EPlaceSolver::BuildGrid() {
    NumBinsX_ = NearestPow2(DieW_);
    NumBinsY_ = NearestPow2(DieH_);
    BinW_ = DieW_ / static_cast<double>(NumBinsX_);
    BinH_ = DieH_ / static_cast<double>(NumBinsY_);
    DctX_ = EPlaceDct1D(NumBinsX_);
    DctY_ = EPlaceDct1D(NumBinsY_);

    const FlatPlacementBins& bins = DensityManager_->flat_placement_bins();
    size_t MaxBin = 0;
    size_t NumBins = 0;
    for (FlatPlacementBinId BinId : bins.bins()) {
        MaxBin = std::max(MaxBin, size_t(BinId) + 1);
        NumBins++;
    }
    NumDensityManagerBins_ = std::max(MaxBin, NumBins);

    int GridW = static_cast<int>(device_grid_width_);
    int GridH = static_cast<int>(device_grid_height_);
    TileBin_.assign(static_cast<size_t>(GridW) * static_cast<size_t>(GridH), -1);
    for (int x = 0; x < GridW; x++) {
        for (int y = 0; y < GridH; y++) {
            FlatPlacementBinId BinId = DensityManager_->get_bin(x + 0.5, y + 0.5, 0.0);
            TileBin_[static_cast<size_t>(y) * static_cast<size_t>(GridW) + static_cast<size_t>(x)] = static_cast<int>(size_t(BinId));
        }
    }
}

void EPlaceSolver::BuildDensitySystems() {
    const FlatPlacementMassCalculator& MassCalc = DensityManager_->mass_calculator();
    const PrimitiveDimManager& DimManager = MassCalc.get_dim_manager();
    const PrimitiveVector& used = DensityManager_->get_used_dims_mask();
    const FlatPlacementBins& bins = DensityManager_->flat_placement_bins();
    int GridW = static_cast<int>(device_grid_width_);
    int GridH = static_cast<int>(device_grid_height_);
    double BinArea = BinW_ * BinH_;

    size_t NextFiller = NumMovableNodes_;
    for (PrimitiveVectorDim Dim : DimManager.dims()) {
        if (used.get_dim_val(Dim) == 0.0f)
            continue;

        DensitySystem sys;
        sys.Dim = Dim;
        sys.Name = DimManager.get_dim_name(Dim);

        double TotalCap = 0.0;
        sys.BinCapacity.assign(NumDensityManagerBins_, 0.0);
        for (FlatPlacementBinId BinId : bins.bins()) {
            double capacity = DensityManager_->get_bin_capacity(BinId).get_dim_val(Dim);
            double target = DensityManager_->get_bin_target_density(BinId);
            double TargetCap = static_cast<double>(capacity) * static_cast<double>(target);
            sys.BinCapacity[size_t(BinId)] = TargetCap;
            TotalCap += TargetCap;
        }

        sys.TotalMovableMass = 0.0;
        std::vector<double> BlockMass;
        std::vector<int> BlockNodes;
        for (size_t i = 0; i < MovableNodeBlk_.size(); i++) {
            double mass = MassCalc.get_block_mass(MovableNodeBlk_[i]).get_dim_val(Dim);
            if (mass <= 0.0)
                continue;
            BlockNodes.push_back(static_cast<int>(i));
            BlockMass.push_back(mass);
            sys.TotalMovableMass += mass;
        }
        if (sys.TotalMovableMass <= 0.0 || TotalCap <= 0.0) {
            if (sys.TotalMovableMass > 0.0) {
                VTR_LOG_WARN("ePlace: dimension %s has movable mass but no capacity. "
                             "Its density penalty is disabled.\n",
                             sys.Name.c_str());
            }
            continue;
        }

        sys.CapacityScale = 1.0;
        if (sys.TotalMovableMass > TotalCap) {
            sys.CapacityScale = sys.TotalMovableMass / TotalCap;
            VTR_LOG_WARN("ePlace: dimension %s is oversubscribed (mass %g, target capacity %g). "
                         "Capacities are scaled by %.3f so the mass can spread.\n",
                         sys.Name.c_str(),
                         sys.TotalMovableMass,
                         TotalCap,
                         sys.CapacityScale);
        }

        // The fullest tile is treated as completely free. Every other tile is
        // partly blocked, which is what pushes cells off the tiles that cannot
        // implement this primitive.
        sys.MaxCapacityDensity = 0.0;
        for (int x = 0; x < GridW; x++) {
            for (int y = 0; y < GridH; y++) {
                int BinIndex = TileBin_[static_cast<size_t>(y) * static_cast<size_t>(GridW) + static_cast<size_t>(x)];
                if (BinIndex < 0)
                    continue;
                const vtr::Rect<double>& region = bins.bin_region(FlatPlacementBinId(static_cast<size_t>(BinIndex)));
                double TileArea = region.width() * region.height();
                if (TileArea <= 0.0)
                    continue;
                double density = sys.BinCapacity[static_cast<size_t>(BinIndex)] * sys.CapacityScale / TileArea;
                sys.MaxCapacityDensity = std::max(sys.MaxCapacityDensity, density);
            }
        }
        if (!(sys.MaxCapacityDensity > 0.0))
            continue;

        auto StretchInstance = [&](double mass) {
            double area = mass / sys.MaxCapacityDensity;
            double side = std::sqrt(std::max(area, 1e-12));
            double StretchedW = std::max(std::sqrt(2.0) * BinW_, side);
            double StretchedH = std::max(std::sqrt(2.0) * BinH_, side);
            sys.InstArea.push_back(area);
            sys.InstHalfW.push_back(0.5 * StretchedW);
            sys.InstHalfH.push_back(0.5 * StretchedH);
            sys.InstChargeDensity.push_back(area / (StretchedW * StretchedH));
        };

        sys.NumBlockInsts = BlockNodes.size();
        for (size_t i = 0; i < BlockNodes.size(); i++) {
            sys.InstNode.push_back(BlockNodes[i]);
            sys.InstMass.push_back(BlockMass[i]);
            StretchInstance(BlockMass[i]);
        }

        double FillerMassTotal = std::max(TotalCap * sys.CapacityScale - sys.TotalMovableMass, 0.0);
        if (FillerMassTotal > 0.0 && !BlockMass.empty()) {
            std::vector<double> sorted = BlockMass;
            std::sort(sorted.begin(), sorted.end());
            double median = sorted[sorted.size() / 2];
            if (median <= 0.0)
                median = FillerMassTotal;
            size_t NumFillers = static_cast<size_t>(FillerMassTotal / median);
            constexpr size_t kMaxFillers = 100000;
            if (NumFillers > kMaxFillers)
                NumFillers = kMaxFillers;
            if (NumFillers > 0) {
                double each = FillerMassTotal / static_cast<double>(NumFillers);
                for (size_t i = 0; i < NumFillers; i++) {
                    int node = static_cast<int>(NextFiller++);
                    sys.InstNode.push_back(node);
                    sys.InstMass.push_back(each);
                    StretchInstance(each);
                }
            }
        }

        // Fixed charge: the part of each bin that this dimension cannot use,
        // plus the mass of fixed blocks. Clamped at a full bin.
        sys.FixedMap.assign(NumBinsX_ * NumBinsY_, 0.0);
        for (int x = 0; x < GridW; x++) {
            for (int y = 0; y < GridH; y++) {
                int BinIndex = TileBin_[static_cast<size_t>(y) * static_cast<size_t>(GridW) + static_cast<size_t>(x)];
                double blocked = 1.0;
                if (BinIndex >= 0) {
                    const vtr::Rect<double>& region = bins.bin_region(FlatPlacementBinId(static_cast<size_t>(BinIndex)));
                    double TileArea = region.width() * region.height();
                    if (TileArea > 0.0) {
                        double density = sys.BinCapacity[static_cast<size_t>(BinIndex)] * sys.CapacityScale / TileArea;
                        blocked = ClampDouble(1.0 - density / sys.MaxCapacityDensity, 0.0, 1.0);
                    }
                }
                // A tile may cover several electrostatic bins (or a fraction of one).
                double TileXl = static_cast<double>(x);
                double TileXh = TileXl + 1.0;
                double TileYl = static_cast<double>(y);
                double TileYh = TileYl + 1.0;
                int ix0 = std::max(0, static_cast<int>(std::floor(TileXl / BinW_)));
                int ix1 = std::min(static_cast<int>(NumBinsX_) - 1, static_cast<int>(std::floor((TileXh - 1e-12) / BinW_)));
                int iy0 = std::max(0, static_cast<int>(std::floor(TileYl / BinH_)));
                int iy1 = std::min(static_cast<int>(NumBinsY_) - 1, static_cast<int>(std::floor((TileYh - 1e-12) / BinH_)));
                for (int iy = iy0; iy <= iy1; iy++) {
                    double by0 = iy * BinH_;
                    double by1 = by0 + BinH_;
                    double yov = std::min(TileYh, by1) - std::max(TileYl, by0);
                    if (yov <= 0.0)
                        continue;
                    for (int ix = ix0; ix <= ix1; ix++) {
                        double bx0 = ix * BinW_;
                        double bx1 = bx0 + BinW_;
                        double xov = std::min(TileXh, bx1) - std::max(TileXl, bx0);
                        if (xov <= 0.0)
                            continue;
                        size_t index = static_cast<size_t>(iy) * NumBinsX_ + static_cast<size_t>(ix);
                        sys.FixedMap[index] += blocked * xov * yov / BinArea;
                    }
                }
            }
        }

        // Fixed blocks are added on the first electrostatic solve, once their
        // coordinates are known. Clamp so a bin is never more than full.
        for (double& value : sys.FixedMap)
            value = std::min(value, 1.0);
        sys.DensityMap.assign(sys.FixedMap.size(), 0.0);
        sys.FieldX.assign(sys.FixedMap.size(), 0.0);
        sys.FieldY.assign(sys.FixedMap.size(), 0.0);
        sys.BinUtilization.assign(NumDensityManagerBins_, 0.0);
        Systems_.push_back(std::move(sys));
    }

    NumFillerNodes_ = NextFiller - NumMovableNodes_;
    NumVarNodes_ = NextFiller;
    NumNodes_ = NumVarNodes_;
}

void EPlaceSolver::BuildNets() {
    std::vector<int> seen(NumNodes_, -1);
    int stamp = 0;
    std::vector<int> UniqueNodes;
    for (APNetId NetId : netlist_.nets()) {
        if (netlist_.net_is_ignored(NetId))
            continue;
        if (netlist_.net_pins(NetId).size() < 2)
            continue;
        stamp++;
        UniqueNodes.clear();
        for (APPinId PinId : netlist_.net_pins(NetId)) {
            APBlockId BlkId = netlist_.pin_block(PinId);
            int node = BlkNode_[BlkId];
            if (node < 0 || seen[static_cast<size_t>(node)] == stamp)
                continue;
            seen[static_cast<size_t>(node)] = stamp;
            UniqueNodes.push_back(node);
        }
        if (UniqueNodes.size() < 2)
            continue;
        NetPinStart_.push_back(static_cast<int>(NetPinNode_.size()));
        NetPinNode_.insert(NetPinNode_.end(), UniqueNodes.begin(), UniqueNodes.end());
        NetId_.push_back(NetId);
        NetWeight_.push_back(net_weights_[NetId]);
        NetWireFactor_.push_back(RisaWireFactor(netlist_.net_pins(NetId).size()));
        MaxNetDegree_ = std::max(MaxNetDegree_, UniqueNodes.size());
    }
    NetPinStart_.push_back(static_cast<int>(NetPinNode_.size()));
}

void EPlaceSolver::BuildRoutingCapacity() {
    RoutingEnabled_ = false;
    RoutingActive_ = false;
    if (!(RoutabilityWeight_ > 0.0))
        return;

    const t_chan_width& ChanWidth = g_vpr_ctx.device().chan_width;
    int GridW = static_cast<int>(device_grid_width_);
    int GridH = static_cast<int>(device_grid_height_);
    if (static_cast<int>(ChanWidth.x_list.size()) != GridH || static_cast<int>(ChanWidth.y_list.size()) != GridW) {
        VTR_LOG_WARN("ePlace: channel widths are not available yet, so the routability "
                     "penalty is disabled. It needs the routing resource graph, which is "
                     "built when timing analysis is on.\n");
        return;
    }

    int MaxH = 0;
    int MaxV = 0;
    for (int value : ChanWidth.x_list)
        MaxH = std::max(MaxH, value);
    for (int value : ChanWidth.y_list)
        MaxV = std::max(MaxV, value);
    if (MaxH <= 0 && MaxV <= 0) {
        VTR_LOG_WARN("ePlace: every channel has width 0, so the routability penalty is disabled.\n");
        return;
    }
    if (MaxH <= 0)
        MaxH = MaxV;
    if (MaxV <= 0)
        MaxV = MaxH;

    size_t NumTiles = static_cast<size_t>(GridW) * static_cast<size_t>(GridH);
    RouteCapH_.assign(NumTiles, 0.0);
    RouteCapV_.assign(NumTiles, 0.0);
    RouteDemandH_.assign(NumTiles, 0.0);
    RouteDemandV_.assign(NumTiles, 0.0);
    RouteMultH_.assign(NumTiles, 0.0);
    RouteMultV_.assign(NumTiles, 0.0);
    RoutePriceH_.assign(NumTiles, 0.0);
    RoutePriceV_.assign(NumTiles, 0.0);
    for (int y = 0; y < GridH; y++) {
        int TracksH = ChanWidth.x_list[static_cast<size_t>(y)];
        if (TracksH <= 0)
            TracksH = MaxH;
        for (int x = 0; x < GridW; x++) {
            int TracksV = ChanWidth.y_list[static_cast<size_t>(x)];
            if (TracksV <= 0)
                TracksV = MaxV;
            size_t index = static_cast<size_t>(y) * static_cast<size_t>(GridW) + static_cast<size_t>(x);
            RouteCapH_[index] = TracksH * RouteTargetUtil_;
            RouteCapV_[index] = TracksV * RouteTargetUtil_;
        }
    }
    RoutingEnabled_ = true;
    VTR_LOG("\tRoutability penalty: horizontal capacity up to %g, vertical up to %g (target utilization %.2f)\n",
            MaxH * RouteTargetUtil_,
            MaxV * RouteTargetUtil_,
            RouteTargetUtil_);
}

void EPlaceSolver::ClampToDevice(std::vector<double>& x, std::vector<double>& y) const {
    double xmax = std::max(0.0, DieW_ - 1e-6);
    double ymax = std::max(0.0, DieH_ - 1e-6);
    for (size_t i = 0; i < NumVarNodes_; i++) {
        x[i] = ClampDouble(x[i], 0.0, xmax);
        y[i] = ClampDouble(y[i], 0.0, ymax);
    }
}

void EPlaceSolver::InitializePlacement(const PartialPlacement& PPlacement) {
    // Fixed blocks keep the location the netlist gave them. A dimension left
    // unfixed (stored as -1) is parked at the center of the device.
    double PinX = 0.0;
    double PinY = 0.0;
    double PinW = 0.0;
    for (size_t i = 0; i < FixedNodeBlk_.size(); i++) {
        APBlockId BlkId = FixedNodeBlk_[i];
        size_t node = NumVarNodes_ + i;
        double px = PPlacement.block_x_locs[BlkId];
        double py = PPlacement.block_y_locs[BlkId];
        if (px < 0.0)
            px = 0.5 * DieW_;
        if (py < 0.0)
            py = 0.5 * DieH_;
        X_[node] = ClampDouble(px, 0.0, std::max(0.0, DieW_ - 1e-6));
        Y_[node] = ClampDouble(py, 0.0, std::max(0.0, DieH_ - 1e-6));
        double Weight = static_cast<double>(netlist_.block_pins(BlkId).size());
        PinX += Weight * X_[node];
        PinY += Weight * Y_[node];
        PinW += Weight;
    }

    double CenterX = PinW > 0.0 ? PinX / PinW : 0.5 * DieW_;
    double CenterY = PinW > 0.0 ? PinY / PinW : 0.5 * DieH_;
    std::mt19937 rng(1);
    double sigma = 0.001 * std::min(DieW_, DieH_);
    std::normal_distribution<double> noise(0.0, sigma);
    for (size_t i = 0; i < NumMovableNodes_; i++) {
        X_[i] = CenterX + noise(rng);
        Y_[i] = CenterY + noise(rng);
    }

    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const FlatPlacementBins& bins = DensityManager_->flat_placement_bins();
    for (const DensitySystem& sys : Systems_) {
        std::vector<double> cdf;
        cdf.reserve(NumDensityManagerBins_);
        double total = 0.0;
        std::vector<FlatPlacementBinId> ids;
        for (FlatPlacementBinId BinId : bins.bins()) {
            double Weight = 0.0;
            if (size_t(BinId) < sys.BinCapacity.size())
                Weight = std::max(0.0, sys.BinCapacity[size_t(BinId)]);
            total += Weight;
            cdf.push_back(total);
            ids.push_back(BinId);
        }
        for (size_t inst = sys.NumBlockInsts; inst < sys.InstNode.size(); inst++) {
            int node = sys.InstNode[inst];
            if (ids.empty() || total <= 0.0) {
                X_[static_cast<size_t>(node)] = CenterX;
                Y_[static_cast<size_t>(node)] = CenterY;
                continue;
            }
            double pick = uni(rng) * total;
            auto found = std::lower_bound(cdf.begin(), cdf.end(), pick);
            size_t which = static_cast<size_t>(std::distance(cdf.begin(), found));
            if (which >= ids.size())
                which = ids.size() - 1;
            const vtr::Rect<double>& region = bins.bin_region(ids[which]);
            X_[static_cast<size_t>(node)] = region.xmin() + uni(rng) * std::max(0.0, region.width());
            Y_[static_cast<size_t>(node)] = region.ymin() + uni(rng) * std::max(0.0, region.height());
        }
    }
    ClampToDevice(X_, Y_);
}

void EPlaceSolver::UpdateWlPrecond() {
    std::fill(WlPrecond_.begin(), WlPrecond_.end(), 0.0);
    for (size_t net = 0; net < NetId_.size(); net++) {
        int begin = NetPinStart_[net];
        int end = NetPinStart_[net + 1];
        int degree = end - begin;
        if (degree < 2 || NetWeight_[net] == 0.0)
            continue;
        double share = NetWeight_[net] / static_cast<double>(degree - 1);
        for (int pin = begin; pin < end; pin++)
            WlPrecond_[static_cast<size_t>(NetPinNode_[pin])] += share;
    }
    for (const TimingConnection& conn : TimingConns_) {
        double share = 0.5 * (conn.WeightX + conn.WeightY);
        WlPrecond_[static_cast<size_t>(conn.DriverNode)] += share;
        WlPrecond_[static_cast<size_t>(conn.SinkNode)] += share;
    }
    for (DensitySystem& sys : Systems_) {
        double sum = 0.0;
        for (size_t i = 0; i < sys.NumBlockInsts; i++)
            sum += WlPrecond_[static_cast<size_t>(sys.InstNode[i])];
        sys.Weight = sum;
        sys.WlPrecondMean = sys.NumBlockInsts > 0 ? sum / static_cast<double>(sys.NumBlockInsts) : 1.0;
        if (!(sys.WlPrecondMean > 0.0))
            sys.WlPrecondMean = 1.0;
    }
}

void EPlaceSolver::UpdateGamma() {
    double base = 0.5 * BaseGammaCoeff_ * (BinW_ + BinH_);
    double slope = 2.0 / (1.0 - StopOverflow_);
    double intercept = 1.0 - slope;
    double numer = 0.0;
    double denom = 0.0;
    if (Systems_.empty()) {
        Gamma_ = std::max(base, 1e-3);
        return;
    }
    for (const DensitySystem& sys : Systems_) {
        double Weight = sys.Weight > 0.0 ? sys.Weight : 1.0;
        double factor = std::pow(10.0, slope * ClampDouble(sys.Overflow, 0.0, 1.0) + intercept);
        numer += Weight * base * factor;
        denom += Weight;
    }
    Gamma_ = std::max(denom > 0.0 ? numer / denom : base, 1e-3);
}

void EPlaceSolver::UpdateOverflow() {
    int GridW = static_cast<int>(device_grid_width_);
    int GridH = static_cast<int>(device_grid_height_);
    double numer = 0.0;
    double denom = 0.0;
    for (DensitySystem& sys : Systems_) {
        std::fill(sys.BinUtilization.begin(), sys.BinUtilization.end(), 0.0);
        for (size_t i = 0; i < sys.NumBlockInsts; i++) {
            int node = sys.InstNode[i];
            int tx = static_cast<int>(std::floor(X_[static_cast<size_t>(node)]));
            int ty = static_cast<int>(std::floor(Y_[static_cast<size_t>(node)]));
            tx = std::max(0, std::min(GridW - 1, tx));
            ty = std::max(0, std::min(GridH - 1, ty));
            int BinIndex = TileBin_[static_cast<size_t>(ty) * static_cast<size_t>(GridW) + static_cast<size_t>(tx)];
            if (BinIndex < 0 || static_cast<size_t>(BinIndex) >= sys.BinUtilization.size())
                continue;
            sys.BinUtilization[static_cast<size_t>(BinIndex)] += sys.InstMass[i];
        }
        double OverflowMass = 0.0;
        for (size_t bin = 0; bin < sys.BinUtilization.size() && bin < sys.BinCapacity.size(); bin++) {
            double limit = sys.BinCapacity[bin] * sys.CapacityScale;
            OverflowMass += std::max(0.0, sys.BinUtilization[bin] - limit);
        }
        sys.Overflow = sys.TotalMovableMass > 0.0 ? OverflowMass / sys.TotalMovableMass : 0.0;
        double Weight = sys.Weight > 0.0 ? sys.Weight : sys.TotalMovableMass;
        numer += Weight * sys.Overflow;
        denom += Weight;
    }
    AvgOverflow_ = denom > 0.0 ? numer / denom : 0.0;
    if (AvgOverflow_ < BestOverflow_ - 1e-5) {
        BestOverflow_ = AvgOverflow_;
        NumStalledIters_ = 0;
    } else if (TotalNumIters_ > 0) {
        NumStalledIters_++;
    }
}

void EPlaceSolver::InitializeLambdas() {
    if (Systems_.empty()) {
        LambdaStep_ = 0.0;
        return;
    }
    // Energy of the initial placement, then the quadratic coefficient, then
    // the gradient of Phi + 0.5 * Cs * Phi^2 with the multipliers set to one.
    for (DensitySystem& sys : Systems_)
        sys.Cs = 0.0;
    ComputeDensityTerms(X_, Y_, false);
    for (DensitySystem& sys : Systems_) {
        sys.Phi0 = std::max(sys.Phi, 1e-12);
        sys.Cs = LambdaBeta_ / sys.Phi0;
    }
    ComputeDensityTerms(X_, Y_, false);
    ComputeWirelengthTerms(X_, Y_);

    double WlL1 = L1Of(WlGradX_, WlGradY_, NumVarNodes_);
    std::vector<double> SubgradHat(Systems_.size(), 0.0);
    std::vector<double> DensityL1(Systems_.size(), 0.0);
    double dot = 0.0;
    for (size_t s = 0; s < Systems_.size(); s++) {
        DensitySystem& sys = Systems_[s];
        double PhiHat = sys.Phi / sys.Phi0;
        SubgradHat[s] = PhiHat + 0.5 * LambdaBeta_ * PhiHat * PhiHat;
        double norm = 0.0;
        for (int NodeId : sys.InstNode) {
            size_t node = static_cast<size_t>(NodeId);
            norm += std::abs(DensityGradX_[node]) + std::abs(DensityGradY_[node]);
        }
        DensityL1[s] = norm;
        dot += norm * SubgradHat[s];
    }
    double coef = (dot > 1e-18 && WlL1 > 0.0) ? LambdaEta_ * WlL1 / dot : 0.0;
    for (size_t s = 0; s < Systems_.size(); s++)
        Systems_[s].Lambda = std::max(0.0, SubgradHat[s] * coef);

    std::vector<double> lambdas;
    lambdas.reserve(Systems_.size());
    for (const DensitySystem& sys : Systems_)
        lambdas.push_back(sys.Lambda);
    LambdaStep_ = (LambdaAlphaLow_ - 1.0) * L2OfScalars(lambdas);
}

void EPlaceSolver::InitializeNesterov() {
    ClampToDevice(X_, Y_);
    MajorX_ = X_;
    MajorY_ = Y_;
    Evaluate(X_, Y_, GradX_, GradY_);
    NesterovA_ = 1.0;

    // Barzilai-Borwein step from a short unclamped probe, as in ePlace.
    constexpr double kProbe = 0.1;
    for (size_t i = 0; i < NumVarNodes_; i++) {
        CandX_[i] = X_[i] - kProbe * GradX_[i];
        CandY_[i] = Y_[i] - kProbe * GradY_[i];
    }
    for (size_t i = NumVarNodes_; i < NumNodes_; i++) {
        CandX_[i] = X_[i];
        CandY_[i] = Y_[i];
    }
    CandGradX_ = GradX_;
    CandGradY_ = GradY_;
    Evaluate(CandX_, CandY_, GradX_, GradY_);
    double numer = 0.0;
    double denom = 0.0;
    for (size_t i = 0; i < NumVarNodes_; i++) {
        double dvx = CandX_[i] - X_[i];
        double dvy = CandY_[i] - Y_[i];
        double dgx = GradX_[i] - CandGradX_[i];
        double dgy = GradY_[i] - CandGradY_[i];
        numer += dvx * dvx + dvy * dvy;
        denom += dgx * dgx + dgy * dgy;
    }
    GradX_ = CandGradX_;
    GradY_ = CandGradY_;
    StepSize_ = (denom > 0.0 && numer > 0.0) ? std::sqrt(numer / denom) : 0.1;
    StepSize_ = ClampDouble(StepSize_, 1e-8, 1e4);
    NesterovInitialized_ = true;
    GradIsStale_ = false;
}

void EPlaceSolver::solve(unsigned iteration, PartialPlacement& PPlacement) {
    if (NumMovableNodes_ == 0) {
        Converged_ = true;
        StoreSolution(PPlacement);
        return;
    }
    if (Converged_) {
        StoreSolution(PPlacement);
        return;
    }

    if (iteration == 0) {
        InitializePlacement(PPlacement);
        UpdateOverflow();
        UpdateWlPrecond();
        UpdateGamma();
        InitializeLambdas();
        if (log_verbosity_ >= 20)
            CheckGradients();
        InitializeNesterov();
        RunStage(0);
    } else {
        UpdateTimingConnections(PPlacement);
        UpdateWlPrecond();
        UpdateGamma();
        GradIsStale_ = true;
        RunStage(iteration);
        if (TotalNumIters_ >= MinNumIters_ && AvgOverflow_ <= StopOverflow_)
            Converged_ = true;
    }
    if (TotalNumIters_ >= MaxNumIters_ || NumStalledIters_ >= MaxStalledIters_)
        Converged_ = true;
    StoreSolution(PPlacement);
}

void EPlaceSolver::RunStage(unsigned stage) {
    NumStages_++;
    unsigned ran = 0;
    unsigned limit = stage == 0 ? MaxNumIters_ : StageNumIters_;
    while (ran < limit && !Converged_) {
        if (TotalNumIters_ >= MaxNumIters_) {
            Converged_ = true;
            break;
        }
        if (TotalNumIters_ >= MinNumIters_ && NumStalledIters_ >= MaxStalledIters_) {
            Converged_ = true;
            break;
        }
        if (stage == 0 && TotalNumIters_ >= MinNumIters_ && AvgOverflow_ <= FirstStageOverflow_)
            break;
        if (stage > 0 && TotalNumIters_ >= MinNumIters_ && AvgOverflow_ <= StopOverflow_) {
            Converged_ = true;
            break;
        }
        NesterovStep();
        ran++;
    }
    if (log_verbosity_ >= 1) {
        VTR_LOG("\tePlace stage %u: %u steps (total %u), overflow %.4f, gamma %.4f, step %.4g\n",
                stage,
                ran,
                TotalNumIters_,
                AvgOverflow_,
                Gamma_,
                StepSize_);
    }
}

void EPlaceSolver::NesterovStep() {
    if (!NesterovInitialized_ || GradIsStale_) {
        ClampToDevice(X_, Y_);
        Evaluate(X_, Y_, GradX_, GradY_);
        GradIsStale_ = false;
    }

    double ANext = (1.0 + std::sqrt(4.0 * NesterovA_ * NesterovA_ + 1.0)) / 2.0;
    double coef = (NesterovA_ - 1.0) / ANext;
    double alpha = StepSize_;
    for (unsigned attempt = 0; attempt < MaxBacktracks_; attempt++) {
        for (size_t i = 0; i < NumVarNodes_; i++) {
            CandMajorX_[i] = X_[i] - alpha * GradX_[i];
            CandMajorY_[i] = Y_[i] - alpha * GradY_[i];
            CandX_[i] = CandMajorX_[i] + coef * (CandMajorX_[i] - MajorX_[i]);
            CandY_[i] = CandMajorY_[i] + coef * (CandMajorY_[i] - MajorY_[i]);
        }
        for (size_t i = NumVarNodes_; i < NumNodes_; i++) {
            CandMajorX_[i] = X_[i];
            CandMajorY_[i] = Y_[i];
            CandX_[i] = X_[i];
            CandY_[i] = Y_[i];
        }
        ClampToDevice(CandX_, CandY_);
        Evaluate(CandX_, CandY_, CandGradX_, CandGradY_);

        double numer = 0.0;
        double denom = 0.0;
        for (size_t i = 0; i < NumVarNodes_; i++) {
            double dvx = CandX_[i] - X_[i];
            double dvy = CandY_[i] - Y_[i];
            double dgx = CandGradX_[i] - GradX_[i];
            double dgy = CandGradY_[i] - GradY_[i];
            numer += dvx * dvx + dvy * dvy;
            denom += dgx * dgx + dgy * dgy;
        }
        double AlphaNext = (denom > 0.0 && numer > 0.0) ? std::sqrt(numer / denom) : alpha;
        if (!std::isfinite(AlphaNext))
            AlphaNext = alpha;
        AlphaNext = ClampDouble(AlphaNext, 1e-8, 1e4);
        bool accept = AlphaNext > 0.95 * alpha || attempt + 1 >= MaxBacktracks_;
        alpha = AlphaNext;
        if (accept)
            break;
    }

    MajorX_ = CandMajorX_;
    MajorY_ = CandMajorY_;
    X_ = CandX_;
    Y_ = CandY_;
    GradX_ = CandGradX_;
    GradY_ = CandGradY_;
    NesterovA_ = ANext;
    StepSize_ = alpha;
    TotalNumIters_++;

    UpdateLambdas();
    UpdateOverflow();
    if (RoutingEnabled_ && !RoutingActive_ && AvgOverflow_ <= RouteStartOverflow_) {
        RoutingActive_ = true;
        RoutingStartIter_ = static_cast<int>(TotalNumIters_);
        RoutingOverflowAtStart_ = AvgOverflow_;
        std::fill(RouteMultH_.begin(), RouteMultH_.end(), 0.0);
        std::fill(RouteMultV_.begin(), RouteMultV_.end(), 0.0);
        GradIsStale_ = true;
        if (log_verbosity_ >= 1) {
            VTR_LOG("\tePlace routability penalty enabled at iteration %u (overflow %.4f)\n",
                    TotalNumIters_,
                    AvgOverflow_);
        }
    }
    if (RoutingActive_)
        UpdateRoutingMultipliers();
    UpdateGamma();

    if (log_verbosity_ >= 10 || (log_verbosity_ >= 1 && TotalNumIters_ % 25 == 0)) {
        VTR_LOG("\t\tePlace iter %u: overflow %.4f, gamma %.4f, wl %.6g, timing %.6g, route %.6g, step %.4g\n",
                TotalNumIters_,
                AvgOverflow_,
                Gamma_,
                LastTerms_.Wirelength,
                LastTerms_.Timing,
                LastTerms_.Routability,
                StepSize_);
    }
}

void EPlaceSolver::UpdateLambdas() {
    if (Systems_.empty() || !(LambdaStep_ > 0.0))
        return;
    std::vector<double> subgrad(Systems_.size(), 0.0);
    for (size_t s = 0; s < Systems_.size(); s++) {
        double PhiHat = Systems_[s].Phi / Systems_[s].Phi0;
        subgrad[s] = PhiHat + 0.5 * LambdaBeta_ * PhiHat * PhiHat;
    }
    double norm = L2OfScalars(subgrad);
    if (!(norm > 0.0))
        return;
    for (size_t s = 0; s < Systems_.size(); s++)
        Systems_[s].Lambda = std::max(0.0, Systems_[s].Lambda + LambdaStep_ * subgrad[s] / norm);

    double rate = std::log(LambdaBeta_ * norm);
    if (rate < 0.0)
        rate = 0.0;
    rate = rate / (1.0 + rate);
    rate = rate * (LambdaAlphaHigh_ - LambdaAlphaLow_) + LambdaAlphaLow_;
    LambdaStep_ *= rate;
}

void EPlaceSolver::UpdateRoutingMultipliers() {
    ComputeRoutingDemand(X_, Y_);
    double OverflowDemand = 0.0;
    double TotalCap = 0.0;
    RoutingMaxUtil_ = 0.0;
    auto UpdateOne = [&](std::vector<double>& demand,
                          std::vector<double>& mult,
                          std::vector<double>& price,
                          const std::vector<double>& cap) {
        for (size_t i = 0; i < demand.size(); i++) {
            if (!(cap[i] > 0.0)) {
                price[i] = 0.0;
                continue;
            }
            double util = demand[i] / cap[i];
            RoutingMaxUtil_ = std::max(RoutingMaxUtil_, util);
            double violation = util - 1.0;
            mult[i] = ClampDouble(mult[i] + RouteMultStep_ * violation, 0.0, RouteMultMax_);
            // Cap the quadratic term so one pathological bin cannot dominate.
            double extra = RouteRho_ * std::min(std::max(0.0, violation), 5.0);
            price[i] = mult[i] + extra;
            OverflowDemand += std::max(0.0, demand[i] - cap[i]);
            TotalCap += cap[i];
        }
    };
    UpdateOne(RouteDemandH_, RouteMultH_, RoutePriceH_, RouteCapH_);
    UpdateOne(RouteDemandV_, RouteMultV_, RoutePriceV_, RouteCapV_);
    RoutingOverflow_ = TotalCap > 0.0 ? OverflowDemand / TotalCap : 0.0;
}

void EPlaceSolver::StoreSolution(PartialPlacement& PPlacement) const {
    double xmax = std::max(1e-4, DieW_ - 1e-4);
    double ymax = std::max(1e-4, DieH_ - 1e-4);
    for (size_t i = 0; i < MovableNodeBlk_.size(); i++) {
        APBlockId BlkId = MovableNodeBlk_[i];
        PPlacement.block_x_locs[BlkId] = ClampDouble(X_[i], 1e-4, xmax);
        PPlacement.block_y_locs[BlkId] = ClampDouble(Y_[i], 1e-4, ymax);
        if (PPlacement.block_layer_nums[BlkId] < 0.0)
            PPlacement.block_layer_nums[BlkId] = 0.0;
    }
    for (size_t i = 0; i < FixedNodeBlk_.size(); i++) {
        APBlockId BlkId = FixedNodeBlk_[i];
        size_t node = NumVarNodes_ + i;
        if (PPlacement.block_x_locs[BlkId] < 0.0)
            PPlacement.block_x_locs[BlkId] = ClampDouble(X_[node], 1e-4, xmax);
        if (PPlacement.block_y_locs[BlkId] < 0.0)
            PPlacement.block_y_locs[BlkId] = ClampDouble(Y_[node], 1e-4, ymax);
    }
}

void EPlaceSolver::Evaluate(const std::vector<double>& x,
                            const std::vector<double>& y,
                            std::vector<double>& GradX,
                            std::vector<double>& GradY) {
    LastTerms_ = ComputeWirelengthTerms(x, y);
    ComputeDensityTerms(x, y, true);

    std::fill(Precond_.begin(), Precond_.end(), 0.0);
    for (DensitySystem& sys : Systems_) {
        double DensityL1 = 0.0;
        double WireL1 = 0.0;
        for (int NodeId : sys.InstNode) {
            size_t node = static_cast<size_t>(NodeId);
            DensityL1 += std::abs(DensityGradX_[node]) + std::abs(DensityGradY_[node]);
            WireL1 += std::abs(WlGradX_[node]) + std::abs(WlGradY_[node]);
        }
        double ratio = WireL1 > 1e-12 ? DensityL1 / WireL1 : 1.0;
        if (ratio < 1.0)
            ratio = 1.0;
        double Lambda = std::max(sys.Lambda, 1e-12);
        sys.PrecondRatio = ratio;
        double alpha = ratio / Lambda * sys.WlPrecondMean;
        for (size_t inst = 0; inst < sys.InstNode.size(); inst++) {
            size_t node = static_cast<size_t>(sys.InstNode[inst]);
            Precond_[node] += sys.InstArea[inst] * Lambda * alpha;
        }
    }

    for (size_t i = 0; i < NumVarNodes_; i++) {
        double scale = WlPrecond_[i] + Precond_[i];
        if (scale < 1.0)
            scale = 1.0;
        GradX[i] = (WlGradX_[i] + DensityGradX_[i]) / scale;
        GradY[i] = (WlGradY_[i] + DensityGradY_[i]) / scale;
        if (!std::isfinite(GradX[i]) || !std::isfinite(GradY[i])) {
            VPR_FATAL_ERROR(VPR_ERROR_AP,
                            "ePlace gradient became non-finite at node %zu.",
                            i);
        }
    }
    for (size_t i = NumVarNodes_; i < NumNodes_; i++) {
        GradX[i] = 0.0;
        GradY[i] = 0.0;
    }
    TotalNumEvals_++;
}

EPlaceSolver::ObjectiveTerms EPlaceSolver::ComputeWirelengthTerms(const std::vector<double>& x,
                                                                    const std::vector<double>& y) {
    std::fill(WlGradX_.begin(), WlGradX_.end(), 0.0);
    std::fill(WlGradY_.begin(), WlGradY_.end(), 0.0);
    ObjectiveTerms terms;
    double InvGamma = 1.0 / Gamma_;
    bool UseWa = WlModel_ == e_ap_eplace_wl_model::WA;

    for (size_t net = 0; net < NetId_.size(); net++) {
        int begin = NetPinStart_[net];
        int end = NetPinStart_[net + 1];
        int degree = end - begin;
        double Weight = NetWeight_[net];
        if (degree < 2 || Weight == 0.0)
            continue;

        double xmax = -std::numeric_limits<double>::infinity();
        double xmin = std::numeric_limits<double>::infinity();
        double ymax = xmax;
        double ymin = xmin;
        for (int pin = begin; pin < end; pin++) {
            size_t node = static_cast<size_t>(NetPinNode_[pin]);
            xmax = std::max(xmax, x[node]);
            xmin = std::min(xmin, x[node]);
            ymax = std::max(ymax, y[node]);
            ymin = std::min(ymin, y[node]);
        }
        double SumPosX = 0.0, SumNegX = 0.0, SumPosY = 0.0, SumNegY = 0.0;
        double MeanPosX = 0.0, MeanNegX = 0.0, MeanPosY = 0.0, MeanNegY = 0.0;
        for (int pin = begin; pin < end; pin++) {
            size_t node = static_cast<size_t>(NetPinNode_[pin]);
            size_t local = static_cast<size_t>(pin - begin);
            double epx = std::exp((x[node] - xmax) * InvGamma);
            double enx = std::exp((xmin - x[node]) * InvGamma);
            double epy = std::exp((y[node] - ymax) * InvGamma);
            double eny = std::exp((ymin - y[node]) * InvGamma);
            ExpPosX_[local] = epx;
            ExpNegX_[local] = enx;
            ExpPosY_[local] = epy;
            ExpNegY_[local] = eny;
            SumPosX += epx;
            SumNegX += enx;
            SumPosY += epy;
            SumNegY += eny;
            MeanPosX += x[node] * epx;
            MeanNegX += x[node] * enx;
            MeanPosY += y[node] * epy;
            MeanNegY += y[node] * eny;
        }
        double WxPos = MeanPosX / SumPosX;
        double WxNeg = MeanNegX / SumNegX;
        double WyPos = MeanPosY / SumPosY;
        double WyNeg = MeanNegY / SumNegY;
        if (UseWa) {
            terms.Wirelength += Weight * ((WxPos - WxNeg) + (WyPos - WyNeg));
        } else {
            terms.Wirelength += Weight * ((xmax - xmin) + Gamma_ * (std::log(SumPosX) + std::log(SumNegX))
                                          + (ymax - ymin) + Gamma_ * (std::log(SumPosY) + std::log(SumNegY)));
        }
        for (int pin = begin; pin < end; pin++) {
            size_t node = static_cast<size_t>(NetPinNode_[pin]);
            size_t local = static_cast<size_t>(pin - begin);
            double gx;
            double gy;
            if (UseWa) {
                double PosX = ExpPosX_[local] / SumPosX;
                double NegX = ExpNegX_[local] / SumNegX;
                double PosY = ExpPosY_[local] / SumPosY;
                double NegY = ExpNegY_[local] / SumNegY;
                gx = PosX * (1.0 + (x[node] - WxPos) * InvGamma) - NegX * (1.0 - (x[node] - WxNeg) * InvGamma);
                gy = PosY * (1.0 + (y[node] - WyPos) * InvGamma) - NegY * (1.0 - (y[node] - WyNeg) * InvGamma);
            } else {
                gx = ExpPosX_[local] / SumPosX - ExpNegX_[local] / SumNegX;
                gy = ExpPosY_[local] / SumPosY - ExpNegY_[local] / SumNegY;
            }
            WlGradX_[node] += Weight * gx;
            WlGradY_[node] += Weight * gy;
        }
    }

    for (const TimingConnection& conn : TimingConns_) {
        size_t driver = static_cast<size_t>(conn.DriverNode);
        size_t sink = static_cast<size_t>(conn.SinkNode);
        auto AddAxis = [&](double delta, double Weight, bool XAxis) {
            if (Weight == 0.0 || !std::isfinite(delta))
                return;
            double z = delta / (2.0 * Gamma_);
            double deriv;
            double value;
            if (z > 40.0) {
                deriv = 1.0;
                value = std::abs(delta);
            } else if (z < -40.0) {
                deriv = -1.0;
                value = std::abs(delta);
            } else if (UseWa) {
                double th = std::tanh(z);
                double sech = 1.0 / std::cosh(z);
                deriv = th + z * sech * sech;
                value = delta * th;
            } else {
                deriv = std::tanh(z);
                double AbsDelta = std::abs(delta);
                value = AbsDelta + 2.0 * Gamma_ * std::log1p(std::exp(-AbsDelta * InvGamma));
            }
            terms.Timing += Weight * value;
            if (XAxis) {
                WlGradX_[sink] += Weight * deriv;
                WlGradX_[driver] -= Weight * deriv;
            } else {
                WlGradY_[sink] += Weight * deriv;
                WlGradY_[driver] -= Weight * deriv;
            }
        };
        AddAxis(x[sink] - x[driver], conn.WeightX, true);
        AddAxis(y[sink] - y[driver], conn.WeightY, false);
    }

    if (RoutingActive_) {
        bool AnyPrice = false;
        for (double price : RoutePriceH_) {
            if (price > 0.0) {
                AnyPrice = true;
                break;
            }
        }
        if (!AnyPrice) {
            for (double price : RoutePriceV_) {
                if (price > 0.0) {
                    AnyPrice = true;
                    break;
                }
            }
        }
        int GridW = static_cast<int>(device_grid_width_);
        int GridH = static_cast<int>(device_grid_height_);
        if (AnyPrice) {
            for (size_t net = 0; net < NetId_.size(); net++) {
                int begin = NetPinStart_[net];
                int end = NetPinStart_[net + 1];
                int degree = end - begin;
                double amount = RoutabilityWeight_ * net_weights_[NetId_[net]] * NetWireFactor_[net];
                if (degree < 2 || amount == 0.0)
                    continue;
                double xl = std::numeric_limits<double>::infinity();
                double xh = -xl;
                double yl = xl;
                double yh = xh;
                for (int pin = begin; pin < end; pin++) {
                    size_t node = static_cast<size_t>(NetPinNode_[pin]);
                    xl = std::min(xl, x[node]);
                    xh = std::max(xh, x[node]);
                    yl = std::min(yl, y[node]);
                    yh = std::max(yh, y[node]);
                }
                double hd = (yh - yl) + RouteWirePitch_;
                double wd = (xh - xl) + RouteWirePitch_;
                BoxDeriv horiz = IntegratePrice(RoutePriceH_, GridW, GridH, xl, xh, yl - 0.5 * RouteWirePitch_, yh + 0.5 * RouteWirePitch_);
                BoxDeriv vert = IntegratePrice(RoutePriceV_, GridW, GridH, xl - 0.5 * RouteWirePitch_, xh + 0.5 * RouteWirePitch_, yl, yh);
                terms.Routability += amount * (horiz.Integral / hd + vert.Integral / wd);

                // Leibniz rule on the box, plus the dependence of the
                // perpendicular span that the demand is normalized by.
                double gxl = amount * (horiz.DXl / hd + (vert.DXl / wd + vert.Integral / (wd * wd)));
                double gxh = amount * (horiz.DXh / hd + (vert.DXh / wd - vert.Integral / (wd * wd)));
                double gyl = amount * ((horiz.DYl / hd + horiz.Integral / (hd * hd)) + vert.DYl / wd);
                double gyh = amount * ((horiz.DYh / hd - horiz.Integral / (hd * hd)) + vert.DYh / wd);

                double SumPosX = 0.0, SumNegX = 0.0, SumPosY = 0.0, SumNegY = 0.0;
                for (int pin = begin; pin < end; pin++) {
                    size_t node = static_cast<size_t>(NetPinNode_[pin]);
                    size_t local = static_cast<size_t>(pin - begin);
                    ExpPosX_[local] = std::exp((x[node] - xh) * InvGamma);
                    ExpNegX_[local] = std::exp((xl - x[node]) * InvGamma);
                    ExpPosY_[local] = std::exp((y[node] - yh) * InvGamma);
                    ExpNegY_[local] = std::exp((yl - y[node]) * InvGamma);
                    SumPosX += ExpPosX_[local];
                    SumNegX += ExpNegX_[local];
                    SumPosY += ExpPosY_[local];
                    SumNegY += ExpNegY_[local];
                }
                for (int pin = begin; pin < end; pin++) {
                    size_t node = static_cast<size_t>(NetPinNode_[pin]);
                    size_t local = static_cast<size_t>(pin - begin);
                    WlGradX_[node] += gxl * (ExpNegX_[local] / SumNegX) + gxh * (ExpPosX_[local] / SumPosX);
                    WlGradY_[node] += gyl * (ExpNegY_[local] / SumNegY) + gyh * (ExpPosY_[local] / SumPosY);
                }
            }
        }
    }
    return terms;
}

void EPlaceSolver::ComputeDensityTerms(const std::vector<double>& x,
                                         const std::vector<double>& y,
                                         bool UseLambdas) {
    std::fill(DensityGradX_.begin(), DensityGradX_.end(), 0.0);
    std::fill(DensityGradY_.begin(), DensityGradY_.end(), 0.0);
    for (DensitySystem& sys : Systems_) {
        ComputeElectrostatics(sys, x, y);
        double factor = (UseLambdas ? sys.Lambda : 1.0) * (1.0 + sys.Cs * sys.Phi);
        if (factor == 0.0)
            continue;
        for (size_t inst = 0; inst < sys.InstNode.size(); inst++) {
            int node = sys.InstNode[inst];
            double HalfW = sys.InstHalfW[inst];
            double HalfH = sys.InstHalfH[inst];
            double cx = x[static_cast<size_t>(node)];
            double cy = y[static_cast<size_t>(node)];
            // Spread the overlap of the stretched cell, reflecting whatever
            // hangs off the die back inside. Reflected charge adds to the
            // density and subtracts from the force, which is the Neumann
            // boundary expressed on the cell.
            std::fill(OvXDens_.begin(), OvXDens_.end(), 0.0);
            std::fill(OvXForce_.begin(), OvXForce_.end(), 0.0);
            std::fill(OvYDens_.begin(), OvYDens_.end(), 0.0);
            std::fill(OvYForce_.begin(), OvYForce_.end(), 0.0);
            auto paint = [](std::vector<double>& dens, std::vector<double>& force, double lo, double hi, double die, double bin) {
                auto add = [&](double a, double b, double sign) {
                    if (b <= a)
                        return;
                    int i0 = std::max(0, static_cast<int>(std::floor(a / bin)));
                    int i1 = std::min(static_cast<int>(dens.size()) - 1, static_cast<int>(std::floor((b - 1e-12) / bin)));
                    for (int i = i0; i <= i1; i++) {
                        double b0 = i * bin;
                        double ov = std::min(b, b0 + bin) - std::max(a, b0);
                        if (ov > 0.0) {
                            dens[static_cast<size_t>(i)] += ov;
                            force[static_cast<size_t>(i)] += sign * ov;
                        }
                    }
                };
                double a = std::max(lo, 0.0);
                double b = std::min(hi, die);
                if (b > a)
                    add(a, b, 1.0);
                if (lo < 0.0) {
                    double OutHi = std::min(hi, 0.0);
                    double ra = std::max(0.0, -OutHi);
                    double rb = std::min(die, -lo);
                    if (rb > ra)
                        add(ra, rb, -1.0);
                }
                if (hi > die) {
                    double OutLo = std::max(lo, die);
                    double ra = std::max(0.0, 2.0 * die - hi);
                    double rb = std::min(die, 2.0 * die - OutLo);
                    if (rb > ra)
                        add(ra, rb, -1.0);
                }
            };
            paint(OvXDens_, OvXForce_, cx - HalfW, cx + HalfW, DieW_, BinW_);
            paint(OvYDens_, OvYForce_, cy - HalfH, cy + HalfH, DieH_, BinH_);
            double ForceX = 0.0;
            double ForceY = 0.0;
            for (size_t ix = 0; ix < NumBinsX_; ix++) {
                if (OvXDens_[ix] == 0.0 && OvXForce_[ix] == 0.0)
                    continue;
                for (size_t iy = 0; iy < NumBinsY_; iy++) {
                    if (OvYDens_[iy] == 0.0 && OvYForce_[iy] == 0.0)
                        continue;
                    size_t index = iy * NumBinsX_ + ix;
                    ForceX += OvXForce_[ix] * OvYDens_[iy] * sys.FieldX[index];
                    ForceY += OvXDens_[ix] * OvYForce_[iy] * sys.FieldY[index];
                }
            }
            double scale = factor * sys.InstChargeDensity[inst];
            DensityGradX_[static_cast<size_t>(node)] -= scale * ForceX;
            DensityGradY_[static_cast<size_t>(node)] -= scale * ForceY;
        }
    }
}

void EPlaceSolver::ComputeElectrostatics(DensitySystem& sys,
                                          const std::vector<double>& x,
                                          const std::vector<double>& y) {
    const size_t mx = NumBinsX_;
    const size_t ny = NumBinsY_;
    const double BinArea = BinW_ * BinH_;
    sys.DensityMap = sys.FixedMap;

    // Fixed blocks are deposited here because their coordinates are only
    // known after initialization. Their charge is not a variable.
    const FlatPlacementMassCalculator& MassCalc = DensityManager_->mass_calculator();
    for (size_t i = 0; i < FixedNodeBlk_.size(); i++) {
        double mass = MassCalc.get_block_mass(FixedNodeBlk_[i]).get_dim_val(sys.Dim);
        if (mass <= 0.0)
            continue;
        double area = mass / sys.MaxCapacityDensity;
        double side = std::sqrt(std::max(area, 1e-12));
        double HalfW = 0.5 * std::max(std::sqrt(2.0) * BinW_, side);
        double HalfH = 0.5 * std::max(std::sqrt(2.0) * BinH_, side);
        double Weight = area / ((2.0 * HalfW) * (2.0 * HalfH));
        size_t node = NumVarNodes_ + i;
        double cx = x[node];
        double cy = y[node];
        int ix0 = std::max(0, static_cast<int>(std::floor((cx - HalfW) / BinW_)));
        int ix1 = std::min(static_cast<int>(mx) - 1, static_cast<int>(std::floor((cx + HalfW) / BinW_)));
        int iy0 = std::max(0, static_cast<int>(std::floor((cy - HalfH) / BinH_)));
        int iy1 = std::min(static_cast<int>(ny) - 1, static_cast<int>(std::floor((cy + HalfH) / BinH_)));
        for (int iy = iy0; iy <= iy1; iy++) {
            double yov = std::min(cy + HalfH, (iy + 1) * BinH_) - std::max(cy - HalfH, iy * BinH_);
            if (yov <= 0.0)
                continue;
            for (int ix = ix0; ix <= ix1; ix++) {
                double xov = std::min(cx + HalfW, (ix + 1) * BinW_) - std::max(cx - HalfW, ix * BinW_);
                if (xov <= 0.0)
                    continue;
                sys.DensityMap[static_cast<size_t>(iy) * mx + static_cast<size_t>(ix)] += Weight * xov * yov / BinArea;
            }
        }
    }
    for (double& value : sys.DensityMap)
        value = std::min(value, 1.0);

    for (size_t inst = 0; inst < sys.InstNode.size(); inst++) {
        size_t node = static_cast<size_t>(sys.InstNode[inst]);
        double HalfW = sys.InstHalfW[inst];
        double HalfH = sys.InstHalfH[inst];
        double Weight = sys.InstChargeDensity[inst];
        double cx = x[node];
        double cy = y[node];
        std::fill(OvXDens_.begin(), OvXDens_.end(), 0.0);
        std::fill(OvYDens_.begin(), OvYDens_.end(), 0.0);
        auto cover = [](std::vector<double>& dens, double lo, double hi, double die, double bin) {
            auto add = [&](double a, double b) {
                if (b <= a)
                    return;
                int i0 = std::max(0, static_cast<int>(std::floor(a / bin)));
                int i1 = std::min(static_cast<int>(dens.size()) - 1, static_cast<int>(std::floor((b - 1e-12) / bin)));
                for (int i = i0; i <= i1; i++) {
                    double b0 = i * bin;
                    double ov = std::min(b, b0 + bin) - std::max(a, b0);
                    if (ov > 0.0)
                        dens[static_cast<size_t>(i)] += ov;
                }
            };
            double a = std::max(lo, 0.0);
            double b = std::min(hi, die);
            if (b > a)
                add(a, b);
            if (lo < 0.0) {
                double ra = std::max(0.0, -std::min(hi, 0.0));
                double rb = std::min(die, -lo);
                if (rb > ra)
                    add(ra, rb);
            }
            if (hi > die) {
                double ra = std::max(0.0, 2.0 * die - hi);
                double rb = std::min(die, 2.0 * die - std::max(lo, die));
                if (rb > ra)
                    add(ra, rb);
            }
        };
        cover(OvXDens_, cx - HalfW, cx + HalfW, DieW_, BinW_);
        cover(OvYDens_, cy - HalfH, cy + HalfH, DieH_, BinH_);
        for (size_t ix = 0; ix < mx; ix++) {
            if (OvXDens_[ix] == 0.0)
                continue;
            for (size_t iy = 0; iy < ny; iy++) {
                if (OvYDens_[iy] == 0.0)
                    continue;
                sys.DensityMap[iy * mx + ix] += Weight * OvXDens_[ix] * OvYDens_[iy] / BinArea;
            }
        }
    }

    // DCT along x, then along y. A[u, v] = sum rho cos(pi u (i+1/2)/M) cos(pi v (j+1/2)/N).
    for (size_t iy = 0; iy < ny; iy++) {
        for (size_t ix = 0; ix < mx; ix++)
            LineIn_[ix] = sys.DensityMap[iy * mx + ix];
        DctX_.Forward(LineIn_.data(), LineOut_.data());
        for (size_t ix = 0; ix < mx; ix++)
            SpectralTmp_[iy * mx + ix] = LineOut_[ix];
    }
    for (size_t iu = 0; iu < mx; iu++) {
        for (size_t iy = 0; iy < ny; iy++)
            LineIn_[iy] = SpectralTmp_[iy * mx + iu];
        DctY_.Forward(LineIn_.data(), LineOut_.data());
        for (size_t iv = 0; iv < ny; iv++)
            Spectral_[iv * mx + iu] = LineOut_[iv];
    }

    double energy = 0.0;
    for (size_t iv = 0; iv < ny; iv++) {
        for (size_t iu = 0; iu < mx; iu++) {
            size_t index = iv * mx + iu;
            double cu = iu == 0 ? 1.0 : 2.0;
            double cv = iv == 0 ? 1.0 : 2.0;
            double coeff = Spectral_[index] * cu * cv / static_cast<double>(mx * ny);
            Spectral_[index] = coeff;
            if (iu == 0 && iv == 0) {
                FieldXCoeff_[index] = 0.0;
                FieldYCoeff_[index] = 0.0;
                continue;
            }
            double wu = kPi * static_cast<double>(iu) / (static_cast<double>(mx) * BinW_);
            double wv = kPi * static_cast<double>(iv) / (static_cast<double>(ny) * BinH_);
            double denom = wu * wu + wv * wv;
            FieldXCoeff_[index] = coeff * wu / denom;
            FieldYCoeff_[index] = coeff * wv / denom;
            double eu = iu == 0 ? 1.0 : 0.5;
            double ev = iv == 0 ? 1.0 : 0.5;
            energy += coeff * coeff / denom * (static_cast<double>(mx) * eu) * (static_cast<double>(ny) * ev);
        }
    }
    sys.Phi = std::max(0.0, 0.5 * BinArea * energy);

    // Ex = sum coeff * sin(pi u (i+1/2)/M) * cos(pi v (j+1/2)/N), and Ey swaps sin/cos.
    for (size_t iv = 0; iv < ny; iv++) {
        for (size_t iu = 0; iu < mx; iu++)
            LineIn_[iu] = FieldXCoeff_[iv * mx + iu];
        DctX_.Inverse(LineIn_.data(), nullptr, LineOut_.data());
        for (size_t ix = 0; ix < mx; ix++)
            SpectralTmp_[iv * mx + ix] = LineOut_[ix];
    }
    for (size_t ix = 0; ix < mx; ix++) {
        for (size_t iv = 0; iv < ny; iv++)
            LineIn_[iv] = SpectralTmp_[iv * mx + ix];
        DctY_.Inverse(LineIn_.data(), LineOut_.data(), nullptr);
        for (size_t iy = 0; iy < ny; iy++)
            sys.FieldX[iy * mx + ix] = LineOut_[iy];
    }
    for (size_t iv = 0; iv < ny; iv++) {
        for (size_t iu = 0; iu < mx; iu++)
            LineIn_[iu] = FieldYCoeff_[iv * mx + iu];
        DctX_.Inverse(LineIn_.data(), LineOut_.data(), nullptr);
        for (size_t ix = 0; ix < mx; ix++)
            SpectralTmp_[iv * mx + ix] = LineOut_[ix];
    }
    for (size_t ix = 0; ix < mx; ix++) {
        for (size_t iv = 0; iv < ny; iv++)
            LineIn_[iv] = SpectralTmp_[iv * mx + ix];
        DctY_.Inverse(LineIn_.data(), nullptr, LineOut_.data());
        for (size_t iy = 0; iy < ny; iy++)
            sys.FieldY[iy * mx + ix] = LineOut_[iy];
    }
}

void EPlaceSolver::ComputeRoutingDemand(const std::vector<double>& x,
                                          const std::vector<double>& y) {
    std::fill(RouteDemandH_.begin(), RouteDemandH_.end(), 0.0);
    std::fill(RouteDemandV_.begin(), RouteDemandV_.end(), 0.0);
    int GridW = static_cast<int>(device_grid_width_);
    int GridH = static_cast<int>(device_grid_height_);
    for (size_t net = 0; net < NetId_.size(); net++) {
        int begin = NetPinStart_[net];
        int end = NetPinStart_[net + 1];
        if (end - begin < 2)
            continue;
        double amount = net_weights_[NetId_[net]] * NetWireFactor_[net];
        if (amount == 0.0)
            continue;
        double xl = std::numeric_limits<double>::infinity();
        double xh = -xl;
        double yl = xl;
        double yh = xh;
        for (int pin = begin; pin < end; pin++) {
            size_t node = static_cast<size_t>(NetPinNode_[pin]);
            xl = std::min(xl, x[node]);
            xh = std::max(xh, x[node]);
            yl = std::min(yl, y[node]);
            yh = std::max(yh, y[node]);
        }
        double hd = (yh - yl) + RouteWirePitch_;
        double wd = (xh - xl) + RouteWirePitch_;
        AddBoxDemand(RouteDemandH_, GridW, GridH, xl, xh, yl - 0.5 * RouteWirePitch_, yh + 0.5 * RouteWirePitch_, amount / hd);
        AddBoxDemand(RouteDemandV_, GridW, GridH, xl - 0.5 * RouteWirePitch_, xh + 0.5 * RouteWirePitch_, yl, yh, amount / wd);
    }
}

double EPlaceSolver::GetDelay(const t_physical_tile_loc& from,
                               const t_physical_tile_loc& to,
                               bool& valid) const {
    valid = false;
    if (!PlaceDelayModel_)
        return 0.0;
    float delay = PlaceDelayModel_->delay(from, 0, to, 0);
    if (delay >= ROUTER_LOOKAHEAD_NO_PATH_SENTINEL)
        return 0.0;
    valid = true;
    return delay;
}

double EPlaceSolver::GetDelaySlope(const t_physical_tile_loc& DriverLoc,
                                     const t_physical_tile_loc& SinkLoc,
                                     double CurrentDelay,
                                     bool XDim) const {
    bool CurrentValid = CurrentDelay < static_cast<double>(ROUTER_LOOKAHEAD_NO_PATH_SENTINEL) && CurrentDelay >= 0.0;
    if (!CurrentValid || !PlaceDelayModel_)
        return 1.0;

    int delta = XDim ? SinkLoc.x - DriverLoc.x : SinkLoc.y - DriverLoc.y;
    int step = delta >= 0 ? 1 : -1;
    int MaxVal = XDim ? static_cast<int>(device_grid_width_) : static_cast<int>(device_grid_height_);
    int SinkPos = XDim ? SinkLoc.x : SinkLoc.y;
    auto shifted = [&](int amount) {
        t_physical_tile_loc loc = SinkLoc;
        if (XDim)
            loc.x += amount;
        else
            loc.y += amount;
        return loc;
    };

    bool ForwardValid = false;
    bool BackwardValid = false;
    double ForwardDelay = 0.0;
    double BackwardDelay = 0.0;
    int ForwardPos = SinkPos + step;
    int BackwardPos = SinkPos - step;
    if (ForwardPos >= 0 && ForwardPos < MaxVal)
        ForwardDelay = GetDelay(DriverLoc, shifted(step), ForwardValid);
    if (BackwardPos >= 0 && BackwardPos < MaxVal)
        BackwardDelay = GetDelay(DriverLoc, shifted(-step), BackwardValid);
    if (!ForwardValid && !BackwardValid)
        return 1.0;

    double ForwardDifference = ForwardDelay - CurrentDelay;
    double BackwardDifference = CurrentDelay - BackwardDelay;
    if (!BackwardValid)
        return ForwardDifference;
    if (!ForwardValid)
        return BackwardDifference;
    // At zero separation the central difference of a symmetric delay model is
    // zero, which would ignore the cost of leaving the driver's tile. Use the
    // forward difference there, matching the B2B solver.
    if (delta == 0)
        return ForwardDifference;
    return 0.5 * (ForwardDifference + BackwardDifference);
}

void EPlaceSolver::UpdateTimingConnections(const PartialPlacement& LegalizedPlacement) {
    TimingConns_.clear();
    if (!TimingEnabled_ || ap_timing_tradeoff_ <= 0.0f || !PreClusterTimingManager_.is_valid())
        return;
    const SetupTimingInfo& TimingInfo = PreClusterTimingManager_.get_timing_info();
    int GridW = static_cast<int>(device_grid_width_);
    int GridH = static_cast<int>(device_grid_height_);
    auto TileOf = [&](APBlockId BlkId) {
        int tx = static_cast<int>(std::floor(LegalizedPlacement.block_x_locs[BlkId]));
        int ty = static_cast<int>(std::floor(LegalizedPlacement.block_y_locs[BlkId]));
        tx = std::max(0, std::min(GridW - 1, tx));
        ty = std::max(0, std::min(GridH - 1, ty));
        return t_physical_tile_loc(tx, ty, 0);
    };

    for (APNetId NetId : netlist_.nets()) {
        if (netlist_.net_is_ignored(NetId))
            continue;
        APPinId DriverPin = netlist_.net_driver(NetId);
        if (!DriverPin.is_valid())
            continue;
        APBlockId DriverBlk = netlist_.pin_block(DriverPin);
        int DriverNode = BlkNode_[DriverBlk];
        if (DriverNode < 0)
            continue;
        t_physical_tile_loc DriverLoc = TileOf(DriverBlk);

        auto neighbor = [&](int dx, int dy) {
            return t_physical_tile_loc(std::max(0, std::min(GridW - 1, DriverLoc.x + dx)),
                                       std::max(0, std::min(GridH - 1, DriverLoc.y + dy)),
                                       0);
        };
        int StepX = DriverLoc.x < GridW - 1 ? 1 : (DriverLoc.x > 0 ? -1 : 0);
        int StepY = DriverLoc.y < GridH - 1 ? 1 : (DriverLoc.y > 0 ? -1 : 0);
        bool NormOkX = false;
        bool NormOkY = false;
        double NormX = 1.0;
        double NormY = 1.0;
        if (StepX != 0) {
            double hop = GetDelay(DriverLoc, neighbor(StepX, 0), NormOkX);
            if (NormOkX && hop > 1e-18)
                NormX = 1.0 / hop;
        }
        if (StepY != 0) {
            double hop = GetDelay(DriverLoc, neighbor(0, StepY), NormOkY);
            if (NormOkY && hop > 1e-18)
                NormY = 1.0 / hop;
        }

        for (APPinId SinkPin : netlist_.net_sinks(NetId)) {
            APBlockId SinkBlk = netlist_.pin_block(SinkPin);
            int SinkNode = BlkNode_[SinkBlk];
            if (SinkNode < 0 || SinkNode == DriverNode)
                continue;
            AtomPinId AtomPin = netlist_.pin_atom_pin(SinkPin);
            if (!AtomPin.is_valid())
                continue;
            double crit = TimingInfo.setup_pin_criticality(AtomPin);
            crit = ClampDouble(crit, 0.0, 1.0);
            double multiplier = (1.0 + crit) * PinTimingMult_[SinkPin];
            t_physical_tile_loc SinkLoc = TileOf(SinkBlk);
            bool DelayOk = false;
            double delay = GetDelay(DriverLoc, SinkLoc, DelayOk);
            double SlopeX = GetDelaySlope(DriverLoc, SinkLoc, DelayOk ? delay : ROUTER_LOOKAHEAD_NO_PATH_SENTINEL, true);
            double SlopeY = GetDelaySlope(DriverLoc, SinkLoc, DelayOk ? delay : ROUTER_LOOKAHEAD_NO_PATH_SENTINEL, false);
            SlopeX = std::max(0.0, SlopeX);
            SlopeY = std::max(0.0, SlopeY);
            double base = static_cast<double>(ap_timing_tradeoff_) * net_weights_[NetId] * TimingSlopeFac_ * multiplier;
            TimingConnection conn;
            conn.DriverNode = DriverNode;
            conn.SinkNode = SinkNode;
            conn.WeightX = base * SlopeX * NormX;
            conn.WeightY = base * SlopeY * NormY;
            if (conn.WeightX > 0.0 || conn.WeightY > 0.0)
                TimingConns_.push_back(conn);
        }
    }
}

void EPlaceSolver::update_net_weights(const PreClusterTimingManager& PreClusterTimingManager) {
    double WireScale = 1.0;
    if (PreClusterTimingManager.is_valid() && ap_timing_tradeoff_ > 0.0f) {
        TimingEnabled_ = true;
        WireScale = std::max(0.0, 1.0 - static_cast<double>(ap_timing_tradeoff_));
        const SetupTimingInfo& TimingInfo = PreClusterTimingManager.get_timing_info();
        for (APNetId NetId : netlist_.nets()) {
            if (netlist_.net_is_ignored(NetId))
                continue;
            for (APPinId SinkPin : netlist_.net_sinks(NetId)) {
                AtomPinId AtomPin = netlist_.pin_atom_pin(SinkPin);
                if (!AtomPin.is_valid())
                    continue;
                double crit = ClampDouble(TimingInfo.setup_pin_criticality(AtomPin), 0.0, 1.0);
                double updated = static_cast<double>(PinTimingMult_[SinkPin]);
                updated *= std::exp(TimingMultEta_ * (crit - TimingCritRef_) / (1.0 - TimingCritRef_));
                PinTimingMult_[SinkPin] = static_cast<float>(ClampDouble(updated, 1.0, TimingMultMax_));
            }
        }
        NumTimingUpdates_++;
    }
    for (size_t net = 0; net < NetId_.size(); net++)
        NetWeight_[net] = WireScale * net_weights_[NetId_[net]];
    GradIsStale_ = true;
}

void EPlaceSolver::CheckGradients() {
    ObjectiveTerms base = ComputeWirelengthTerms(X_, Y_);
    std::vector<double> SavedX = WlGradX_;
    std::vector<double> SavedY = WlGradY_;
    double BaseValue = base.Wirelength + base.Timing + base.Routability;
    constexpr double kEps = 1e-4;
    double worst = 0.0;
    size_t checks = 0;
    for (size_t i = 0; i < NumMovableNodes_ && checks < 4; i += std::max(size_t(1), NumMovableNodes_ / 4)) {
        if (WlPrecond_[i] == 0.0)
            continue;
        double original = X_[i];
        X_[i] = original + kEps;
        ObjectiveTerms shifted = ComputeWirelengthTerms(X_, Y_);
        X_[i] = original;
        double numeric = ((shifted.Wirelength + shifted.Timing + shifted.Routability) - BaseValue) / kEps;
        double analytic = SavedX[i];
        double scale = std::max(1.0, std::max(std::abs(numeric), std::abs(analytic)));
        worst = std::max(worst, std::abs(numeric - analytic) / scale);
        checks++;
    }
    ComputeWirelengthTerms(X_, Y_);
    VTR_LOG("\tePlace wirelength/timing gradient check on %zu nodes, worst relative error %g\n",
            checks,
            worst);
    (void)SavedY;
}

void EPlaceSolver::print_statistics() {
    VTR_LOG("ePlace Solver Statistics:\n");
    VTR_LOG("\tNesterov iterations: %u\n", TotalNumIters_);
    VTR_LOG("\tObjective evaluations: %u\n", TotalNumEvals_);
    VTR_LOG("\tStages: %u\n", NumStages_);
    VTR_LOG("\tFinal overflow: %g\n", AvgOverflow_);
    VTR_LOG("\tFinal gamma: %g\n", Gamma_);
    for (const DensitySystem& sys : Systems_) {
        VTR_LOG("\tDimension %s: overflow %g, lambda %g, energy %g\n",
                sys.Name.c_str(),
                sys.Overflow,
                sys.Lambda,
                sys.Phi);
    }
    VTR_LOG("\tTiming updates: %u, timing arcs: %zu\n", NumTimingUpdates_, TimingConns_.size());
    if (!RoutingEnabled_) {
        VTR_LOG("\tRoutability penalty: disabled\n");
    } else if (RoutingStartIter_ < 0) {
        VTR_LOG("\tRoutability penalty: enabled but never activated\n");
    } else {
        VTR_LOG("\tRoutability penalty: activated at iteration %d, demand overflow %g, max utilization %g\n",
                RoutingStartIter_,
                RoutingOverflow_,
                RoutingMaxUtil_);
    }
    if (Converged_)
        VTR_LOG("\tStopped: density target reached or iteration limit hit\n");
}
