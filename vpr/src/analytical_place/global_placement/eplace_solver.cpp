/**
 * @file
 * @brief   ePlace / elfPlace analytical solver.
 *
 * See eplace_solver.h for the objective. The electrostatic model, the density
 * multipliers, the wirelength smoothing schedule, and Nesterov's method follow
 * the open-source elfPlace implementation. The timing and routability terms are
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

double clamp_double(double value, double lo, double hi) {
    return std::max(lo, std::min(hi, value));
}

size_t nearest_pow2(double n) {
    if (n <= 2.0)
        return 2;
    double log_n = std::log2(n);
    double lo = std::floor(log_n);
    double hi = std::ceil(log_n);
    if (hi == lo)
        return size_t(1) << static_cast<size_t>(lo);
    if ((log_n - lo) < (hi - log_n))
        return size_t(1) << static_cast<size_t>(lo);
    return size_t(1) << static_cast<size_t>(hi);
}

// RISA wiring-distribution map: how much wire a net uses relative to its HPWL,
// as a function of the number of pins. Same table as elfPlace.
double risa_wire_factor(size_t num_pins) {
    if (num_pins <= 3)
        return 1.0;
    if (num_pins == 4)
        return 1.0828;
    if (num_pins == 5)
        return 1.1536;
    if (num_pins == 6)
        return 1.2206;
    if (num_pins == 7)
        return 1.2823;
    if (num_pins == 8)
        return 1.3385;
    if (num_pins == 9)
        return 1.3991;
    if (num_pins == 10)
        return 1.4493;
    if (num_pins <= 15)
        return 1.6899;
    if (num_pins <= 20)
        return 1.8924;
    if (num_pins <= 25)
        return 2.0743;
    if (num_pins <= 30)
        return 2.2334;
    if (num_pins <= 35)
        return 2.3892;
    if (num_pins <= 40)
        return 2.5356;
    if (num_pins <= 45)
        return 2.6625;
    return 2.7933;
}

double l1_of(const std::vector<double>& x, const std::vector<double>& y, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; i++)
        sum += std::abs(x[i]) + std::abs(y[i]);
    return sum;
}

double l2_of_scalars(const std::vector<double>& values) {
    double sum = 0.0;
    for (double value : values)
        sum += value * value;
    return std::sqrt(sum);
}

// Integral of a piecewise-constant tile map over a rectangle, and the
// derivative of that integral with respect to each edge of the rectangle.
// An edge that lies outside the die contributes nothing: the map is zero
// there, and moving the edge further out does not change the clipped integral.
struct BoxDeriv {
    double integral = 0.0;
    double d_xl = 0.0;
    double d_xh = 0.0;
    double d_yl = 0.0;
    double d_yh = 0.0;
};

double sample_vertical_edge(const std::vector<double>& price,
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

double sample_horizontal_edge(const std::vector<double>& price,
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

BoxDeriv integrate_price(const std::vector<double>& price,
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
                result.integral += price[static_cast<size_t>(iy) * static_cast<size_t>(width) + static_cast<size_t>(ix)] * xov * yov;
            }
        }
    }
    // Inside the box is to the right of xl and to the left of xh.
    if (xl > 0.0 && xl < static_cast<double>(width))
        result.d_xl = -sample_vertical_edge(price, width, height, xl, yl, yh);
    if (xh > 0.0 && xh < static_cast<double>(width))
        result.d_xh = sample_vertical_edge(price, width, height, std::max(0.0, xh - 1e-9), yl, yh);
    if (yl > 0.0 && yl < static_cast<double>(height))
        result.d_yl = -sample_horizontal_edge(price, width, height, yl, xl, xh);
    if (yh > 0.0 && yh < static_cast<double>(height))
        result.d_yh = sample_horizontal_edge(price, width, height, std::max(0.0, yh - 1e-9), xl, xh);
    return result;
}

void add_box_demand(std::vector<double>& demand,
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

EPlaceSolver::EPlaceSolver(const APNetlist& ap_netlist,
                           const DeviceGrid& device_grid,
                           const AtomNetlist& atom_netlist,
                           const PreClusterTimingManager& pre_cluster_timing_manager,
                           std::shared_ptr<PlaceDelayModel> place_delay_model,
                           std::shared_ptr<FlatPlacementDensityManager> density_manager,
                           float ap_timing_tradeoff,
                           const t_ap_eplace_opts& eplace_opts,
                           int log_verbosity)
    : AnalyticalSolver(ap_netlist, atom_netlist, device_grid, ap_timing_tradeoff, log_verbosity)
    , pre_cluster_timing_manager_(pre_cluster_timing_manager)
    , place_delay_model_(std::move(place_delay_model))
    , density_manager_(std::move(density_manager))
    , wl_model_(eplace_opts.wl_model)
    , base_gamma_coeff_(eplace_opts.gamma)
    , routability_weight_(eplace_opts.routability_weight)
    , die_w_(static_cast<double>(device_grid_width_))
    , die_h_(static_cast<double>(device_grid_height_)) {
    if (device_grid_num_layers_ > 1) {
        VPR_FATAL_ERROR(VPR_ERROR_AP,
                        "The ePlace solver does not support multi-layer devices.");
    }
    if (density_manager_ == nullptr) {
        VPR_FATAL_ERROR(VPR_ERROR_AP,
                        "The ePlace solver requires the flat-placement density manager.");
    }
    if (!(base_gamma_coeff_ > 0.0)) {
        VPR_FATAL_ERROR(VPR_ERROR_AP,
                        "--ap_eplace_gamma must be positive (got %g).",
                        base_gamma_coeff_);
    }
    if (routability_weight_ < 0.0) {
        VPR_FATAL_ERROR(VPR_ERROR_AP,
                        "--ap_eplace_routability_weight must be non-negative (got %g).",
                        routability_weight_);
    }

    pin_timing_mult_.assign(netlist_.pins().size(), 1.0f);
    blk_node_.assign(netlist_.blocks().size(), -1);

    build_nodes();
    build_grid();
    build_density_systems();

    // Fixed blocks come after the fillers so every variable node is contiguous.
    num_fixed_nodes_ = fixed_node_blk_.size();
    num_nodes_ = num_var_nodes_ + num_fixed_nodes_;
    for (size_t i = 0; i < fixed_node_blk_.size(); i++)
        blk_node_[fixed_node_blk_[i]] = static_cast<int>(num_var_nodes_ + i);

    build_nets();
    build_routing_capacity();

    auto resize_nodes = [this](std::vector<double>& values) { values.assign(num_nodes_, 0.0); };
    resize_nodes(x_);
    resize_nodes(y_);
    resize_nodes(major_x_);
    resize_nodes(major_y_);
    resize_nodes(grad_x_);
    resize_nodes(grad_y_);
    resize_nodes(cand_x_);
    resize_nodes(cand_y_);
    resize_nodes(cand_major_x_);
    resize_nodes(cand_major_y_);
    resize_nodes(cand_grad_x_);
    resize_nodes(cand_grad_y_);
    resize_nodes(wl_grad_x_);
    resize_nodes(wl_grad_y_);
    resize_nodes(density_grad_x_);
    resize_nodes(density_grad_y_);
    resize_nodes(precond_);
    resize_nodes(wl_precond_);

    size_t grid_n = num_bins_x_ * num_bins_y_;
    spectral_.assign(grid_n, 0.0);
    spectral_tmp_.assign(grid_n, 0.0);
    field_x_coeff_.assign(grid_n, 0.0);
    field_y_coeff_.assign(grid_n, 0.0);
    size_t line_n = std::max(num_bins_x_, num_bins_y_);
    line_in_.assign(line_n, 0.0);
    line_out_.assign(line_n, 0.0);
    ov_x_dens_.assign(num_bins_x_, 0.0);
    ov_x_force_.assign(num_bins_x_, 0.0);
    ov_y_dens_.assign(num_bins_y_, 0.0);
    ov_y_force_.assign(num_bins_y_, 0.0);
    exp_pos_x_.assign(std::max(max_net_degree_, size_t(1)), 0.0);
    exp_neg_x_.assign(exp_pos_x_.size(), 0.0);
    exp_pos_y_.assign(exp_pos_x_.size(), 0.0);
    exp_neg_y_.assign(exp_pos_x_.size(), 0.0);
    best_overflow_ = std::numeric_limits<double>::infinity();

    VTR_LOG("ePlace solver: %s wirelength, base gamma %g, routability weight %g\n",
            wl_model_ == e_ap_eplace_wl_model::LSE ? "LSE" : "WA",
            base_gamma_coeff_,
            routability_weight_);
    VTR_LOG("\t%zu movable nodes, %zu fillers, %zu fixed nodes, %zu nets\n",
            num_movable_nodes_, num_filler_nodes_, num_fixed_nodes_, net_id_.size());
    VTR_LOG("\tElectrostatic grid: %zu x %zu bins of %.3f x %.3f tiles\n",
            num_bins_x_, num_bins_y_, bin_w_, bin_h_);
    for (const DensitySystem& sys : systems_) {
        VTR_LOG("\tDimension %s: movable mass %g, capacity scale %.3f, %zu blocks, %zu fillers\n",
                sys.name.c_str(),
                sys.total_movable_mass,
                sys.capacity_scale,
                sys.num_block_insts,
                sys.inst_node.size() - sys.num_block_insts);
    }
    if (systems_.empty()) {
        VTR_LOG_WARN("ePlace found no primitive dimension with both mass and capacity. "
                     "The density penalty is disabled.\n");
    }
}

void EPlaceSolver::build_nodes() {
    movable_node_blk_.clear();
    fixed_node_blk_.clear();
    for (APBlockId blk_id : netlist_.blocks()) {
        if (netlist_.block_mobility(blk_id) == APBlockMobility::FIXED) {
            fixed_node_blk_.push_back(blk_id);
        } else {
            blk_node_[blk_id] = static_cast<int>(movable_node_blk_.size());
            movable_node_blk_.push_back(blk_id);
        }
    }
    num_movable_nodes_ = movable_node_blk_.size();
    num_var_nodes_ = num_movable_nodes_;
    num_nodes_ = num_movable_nodes_;
}

void EPlaceSolver::build_grid() {
    num_bins_x_ = nearest_pow2(die_w_);
    num_bins_y_ = nearest_pow2(die_h_);
    bin_w_ = die_w_ / static_cast<double>(num_bins_x_);
    bin_h_ = die_h_ / static_cast<double>(num_bins_y_);
    dct_x_ = EPlaceDct1D(num_bins_x_);
    dct_y_ = EPlaceDct1D(num_bins_y_);

    const FlatPlacementBins& bins = density_manager_->flat_placement_bins();
    size_t max_bin = 0;
    size_t num_bins = 0;
    for (FlatPlacementBinId bin_id : bins.bins()) {
        max_bin = std::max(max_bin, size_t(bin_id) + 1);
        num_bins++;
    }
    num_density_manager_bins_ = std::max(max_bin, num_bins);

    int grid_w = static_cast<int>(device_grid_width_);
    int grid_h = static_cast<int>(device_grid_height_);
    tile_bin_.assign(static_cast<size_t>(grid_w) * static_cast<size_t>(grid_h), -1);
    for (int x = 0; x < grid_w; x++) {
        for (int y = 0; y < grid_h; y++) {
            FlatPlacementBinId bin_id = density_manager_->get_bin(x + 0.5, y + 0.5, 0.0);
            tile_bin_[static_cast<size_t>(y) * static_cast<size_t>(grid_w) + static_cast<size_t>(x)] = static_cast<int>(size_t(bin_id));
        }
    }
}

void EPlaceSolver::build_density_systems() {
    const FlatPlacementMassCalculator& mass_calc = density_manager_->mass_calculator();
    const PrimitiveDimManager& dim_manager = mass_calc.get_dim_manager();
    const PrimitiveVector& used = density_manager_->get_used_dims_mask();
    const FlatPlacementBins& bins = density_manager_->flat_placement_bins();
    int grid_w = static_cast<int>(device_grid_width_);
    int grid_h = static_cast<int>(device_grid_height_);
    double bin_area = bin_w_ * bin_h_;

    size_t next_filler = num_movable_nodes_;
    for (PrimitiveVectorDim dim : dim_manager.dims()) {
        if (used.get_dim_val(dim) == 0.0f)
            continue;

        DensitySystem sys;
        sys.dim = dim;
        sys.name = dim_manager.get_dim_name(dim);

        double total_cap = 0.0;
        sys.bin_capacity.assign(num_density_manager_bins_, 0.0);
        for (FlatPlacementBinId bin_id : bins.bins()) {
            double capacity = density_manager_->get_bin_capacity(bin_id).get_dim_val(dim);
            double target = density_manager_->get_bin_target_density(bin_id);
            double target_cap = static_cast<double>(capacity) * static_cast<double>(target);
            sys.bin_capacity[size_t(bin_id)] = target_cap;
            total_cap += target_cap;
        }

        sys.total_movable_mass = 0.0;
        std::vector<double> block_mass;
        std::vector<int> block_nodes;
        for (size_t i = 0; i < movable_node_blk_.size(); i++) {
            double mass = mass_calc.get_block_mass(movable_node_blk_[i]).get_dim_val(dim);
            if (mass <= 0.0)
                continue;
            block_nodes.push_back(static_cast<int>(i));
            block_mass.push_back(mass);
            sys.total_movable_mass += mass;
        }
        if (sys.total_movable_mass <= 0.0 || total_cap <= 0.0) {
            if (sys.total_movable_mass > 0.0) {
                VTR_LOG_WARN("ePlace: dimension %s has movable mass but no capacity. "
                             "Its density penalty is disabled.\n",
                             sys.name.c_str());
            }
            continue;
        }

        sys.capacity_scale = 1.0;
        if (sys.total_movable_mass > total_cap) {
            sys.capacity_scale = sys.total_movable_mass / total_cap;
            VTR_LOG_WARN("ePlace: dimension %s is oversubscribed (mass %g, target capacity %g). "
                         "Capacities are scaled by %.3f so the mass can spread.\n",
                         sys.name.c_str(),
                         sys.total_movable_mass,
                         total_cap,
                         sys.capacity_scale);
        }

        // The fullest tile is treated as completely free. Every other tile is
        // partly blocked, which is what pushes cells off the tiles that cannot
        // implement this primitive.
        sys.max_capacity_density = 0.0;
        for (int x = 0; x < grid_w; x++) {
            for (int y = 0; y < grid_h; y++) {
                int bin_index = tile_bin_[static_cast<size_t>(y) * static_cast<size_t>(grid_w) + static_cast<size_t>(x)];
                if (bin_index < 0)
                    continue;
                const vtr::Rect<double>& region = bins.bin_region(FlatPlacementBinId(static_cast<size_t>(bin_index)));
                double tile_area = region.width() * region.height();
                if (tile_area <= 0.0)
                    continue;
                double density = sys.bin_capacity[static_cast<size_t>(bin_index)] * sys.capacity_scale / tile_area;
                sys.max_capacity_density = std::max(sys.max_capacity_density, density);
            }
        }
        if (!(sys.max_capacity_density > 0.0))
            continue;

        auto stretch_instance = [&](double mass) {
            double area = mass / sys.max_capacity_density;
            double side = std::sqrt(std::max(area, 1e-12));
            double stretched_w = std::max(std::sqrt(2.0) * bin_w_, side);
            double stretched_h = std::max(std::sqrt(2.0) * bin_h_, side);
            sys.inst_area.push_back(area);
            sys.inst_half_w.push_back(0.5 * stretched_w);
            sys.inst_half_h.push_back(0.5 * stretched_h);
            sys.inst_charge_density.push_back(area / (stretched_w * stretched_h));
        };

        sys.num_block_insts = block_nodes.size();
        for (size_t i = 0; i < block_nodes.size(); i++) {
            sys.inst_node.push_back(block_nodes[i]);
            sys.inst_mass.push_back(block_mass[i]);
            stretch_instance(block_mass[i]);
        }

        double filler_mass_total = std::max(total_cap * sys.capacity_scale - sys.total_movable_mass, 0.0);
        if (filler_mass_total > 0.0 && !block_mass.empty()) {
            std::vector<double> sorted = block_mass;
            std::sort(sorted.begin(), sorted.end());
            double median = sorted[sorted.size() / 2];
            if (median <= 0.0)
                median = filler_mass_total;
            size_t num_fillers = static_cast<size_t>(filler_mass_total / median);
            constexpr size_t kMaxFillers = 100000;
            if (num_fillers > kMaxFillers)
                num_fillers = kMaxFillers;
            if (num_fillers > 0) {
                double each = filler_mass_total / static_cast<double>(num_fillers);
                for (size_t i = 0; i < num_fillers; i++) {
                    int node = static_cast<int>(next_filler++);
                    sys.inst_node.push_back(node);
                    sys.inst_mass.push_back(each);
                    stretch_instance(each);
                }
            }
        }

        // Fixed charge: the part of each bin that this dimension cannot use,
        // plus the mass of fixed blocks. Clamped at a full bin.
        sys.fixed_map.assign(num_bins_x_ * num_bins_y_, 0.0);
        for (int x = 0; x < grid_w; x++) {
            for (int y = 0; y < grid_h; y++) {
                int bin_index = tile_bin_[static_cast<size_t>(y) * static_cast<size_t>(grid_w) + static_cast<size_t>(x)];
                double blocked = 1.0;
                if (bin_index >= 0) {
                    const vtr::Rect<double>& region = bins.bin_region(FlatPlacementBinId(static_cast<size_t>(bin_index)));
                    double tile_area = region.width() * region.height();
                    if (tile_area > 0.0) {
                        double density = sys.bin_capacity[static_cast<size_t>(bin_index)] * sys.capacity_scale / tile_area;
                        blocked = clamp_double(1.0 - density / sys.max_capacity_density, 0.0, 1.0);
                    }
                }
                // A tile may cover several electrostatic bins (or a fraction of one).
                double tile_xl = static_cast<double>(x);
                double tile_xh = tile_xl + 1.0;
                double tile_yl = static_cast<double>(y);
                double tile_yh = tile_yl + 1.0;
                int ix0 = std::max(0, static_cast<int>(std::floor(tile_xl / bin_w_)));
                int ix1 = std::min(static_cast<int>(num_bins_x_) - 1, static_cast<int>(std::floor((tile_xh - 1e-12) / bin_w_)));
                int iy0 = std::max(0, static_cast<int>(std::floor(tile_yl / bin_h_)));
                int iy1 = std::min(static_cast<int>(num_bins_y_) - 1, static_cast<int>(std::floor((tile_yh - 1e-12) / bin_h_)));
                for (int iy = iy0; iy <= iy1; iy++) {
                    double by0 = iy * bin_h_;
                    double by1 = by0 + bin_h_;
                    double yov = std::min(tile_yh, by1) - std::max(tile_yl, by0);
                    if (yov <= 0.0)
                        continue;
                    for (int ix = ix0; ix <= ix1; ix++) {
                        double bx0 = ix * bin_w_;
                        double bx1 = bx0 + bin_w_;
                        double xov = std::min(tile_xh, bx1) - std::max(tile_xl, bx0);
                        if (xov <= 0.0)
                            continue;
                        size_t index = static_cast<size_t>(iy) * num_bins_x_ + static_cast<size_t>(ix);
                        sys.fixed_map[index] += blocked * xov * yov / bin_area;
                    }
                }
            }
        }

        // Fixed blocks are added on the first electrostatic solve, once their
        // coordinates are known. Clamp so a bin is never more than full.
        for (double& value : sys.fixed_map)
            value = std::min(value, 1.0);
        sys.density_map.assign(sys.fixed_map.size(), 0.0);
        sys.field_x.assign(sys.fixed_map.size(), 0.0);
        sys.field_y.assign(sys.fixed_map.size(), 0.0);
        sys.bin_utilization.assign(num_density_manager_bins_, 0.0);
        systems_.push_back(std::move(sys));
    }

    num_filler_nodes_ = next_filler - num_movable_nodes_;
    num_var_nodes_ = next_filler;
    num_nodes_ = num_var_nodes_;
}

void EPlaceSolver::build_nets() {
    std::vector<int> seen(num_nodes_, -1);
    int stamp = 0;
    std::vector<int> unique_nodes;
    for (APNetId net_id : netlist_.nets()) {
        if (netlist_.net_is_ignored(net_id))
            continue;
        if (netlist_.net_pins(net_id).size() < 2)
            continue;
        stamp++;
        unique_nodes.clear();
        for (APPinId pin_id : netlist_.net_pins(net_id)) {
            APBlockId blk_id = netlist_.pin_block(pin_id);
            int node = blk_node_[blk_id];
            if (node < 0 || seen[static_cast<size_t>(node)] == stamp)
                continue;
            seen[static_cast<size_t>(node)] = stamp;
            unique_nodes.push_back(node);
        }
        if (unique_nodes.size() < 2)
            continue;
        net_pin_start_.push_back(static_cast<int>(net_pin_node_.size()));
        net_pin_node_.insert(net_pin_node_.end(), unique_nodes.begin(), unique_nodes.end());
        net_id_.push_back(net_id);
        net_weight_.push_back(net_weights_[net_id]);
        net_wire_factor_.push_back(risa_wire_factor(netlist_.net_pins(net_id).size()));
        max_net_degree_ = std::max(max_net_degree_, unique_nodes.size());
    }
    net_pin_start_.push_back(static_cast<int>(net_pin_node_.size()));
}

void EPlaceSolver::build_routing_capacity() {
    routing_enabled_ = false;
    routing_active_ = false;
    if (!(routability_weight_ > 0.0))
        return;

    const t_chan_width& chan_width = g_vpr_ctx.device().chan_width;
    int grid_w = static_cast<int>(device_grid_width_);
    int grid_h = static_cast<int>(device_grid_height_);
    if (static_cast<int>(chan_width.x_list.size()) != grid_h || static_cast<int>(chan_width.y_list.size()) != grid_w) {
        VTR_LOG_WARN("ePlace: channel widths are not available yet, so the routability "
                     "penalty is disabled. It needs the routing resource graph, which is "
                     "built when timing analysis is on.\n");
        return;
    }

    int max_h = 0;
    int max_v = 0;
    for (int value : chan_width.x_list)
        max_h = std::max(max_h, value);
    for (int value : chan_width.y_list)
        max_v = std::max(max_v, value);
    if (max_h <= 0 && max_v <= 0) {
        VTR_LOG_WARN("ePlace: every channel has width 0, so the routability penalty is disabled.\n");
        return;
    }
    if (max_h <= 0)
        max_h = max_v;
    if (max_v <= 0)
        max_v = max_h;

    size_t num_tiles = static_cast<size_t>(grid_w) * static_cast<size_t>(grid_h);
    route_cap_h_.assign(num_tiles, 0.0);
    route_cap_v_.assign(num_tiles, 0.0);
    route_demand_h_.assign(num_tiles, 0.0);
    route_demand_v_.assign(num_tiles, 0.0);
    route_mult_h_.assign(num_tiles, 0.0);
    route_mult_v_.assign(num_tiles, 0.0);
    route_price_h_.assign(num_tiles, 0.0);
    route_price_v_.assign(num_tiles, 0.0);
    for (int y = 0; y < grid_h; y++) {
        int tracks_h = chan_width.x_list[static_cast<size_t>(y)];
        if (tracks_h <= 0)
            tracks_h = max_h;
        for (int x = 0; x < grid_w; x++) {
            int tracks_v = chan_width.y_list[static_cast<size_t>(x)];
            if (tracks_v <= 0)
                tracks_v = max_v;
            size_t index = static_cast<size_t>(y) * static_cast<size_t>(grid_w) + static_cast<size_t>(x);
            route_cap_h_[index] = tracks_h * route_target_util_;
            route_cap_v_[index] = tracks_v * route_target_util_;
        }
    }
    routing_enabled_ = true;
    VTR_LOG("\tRoutability penalty: horizontal capacity up to %g, vertical up to %g (target utilization %.2f)\n",
            max_h * route_target_util_,
            max_v * route_target_util_,
            route_target_util_);
}

void EPlaceSolver::clamp_to_device(std::vector<double>& x, std::vector<double>& y) const {
    double xmax = std::max(0.0, die_w_ - 1e-6);
    double ymax = std::max(0.0, die_h_ - 1e-6);
    for (size_t i = 0; i < num_var_nodes_; i++) {
        x[i] = clamp_double(x[i], 0.0, xmax);
        y[i] = clamp_double(y[i], 0.0, ymax);
    }
}

void EPlaceSolver::initialize_placement(const PartialPlacement& p_placement) {
    // Fixed blocks keep the location the netlist gave them. A dimension left
    // unfixed (stored as -1) is parked at the center of the device.
    double pin_x = 0.0;
    double pin_y = 0.0;
    double pin_w = 0.0;
    for (size_t i = 0; i < fixed_node_blk_.size(); i++) {
        APBlockId blk_id = fixed_node_blk_[i];
        size_t node = num_var_nodes_ + i;
        double px = p_placement.block_x_locs[blk_id];
        double py = p_placement.block_y_locs[blk_id];
        if (px < 0.0)
            px = 0.5 * die_w_;
        if (py < 0.0)
            py = 0.5 * die_h_;
        x_[node] = clamp_double(px, 0.0, std::max(0.0, die_w_ - 1e-6));
        y_[node] = clamp_double(py, 0.0, std::max(0.0, die_h_ - 1e-6));
        double weight = static_cast<double>(netlist_.block_pins(blk_id).size());
        pin_x += weight * x_[node];
        pin_y += weight * y_[node];
        pin_w += weight;
    }

    double center_x = pin_w > 0.0 ? pin_x / pin_w : 0.5 * die_w_;
    double center_y = pin_w > 0.0 ? pin_y / pin_w : 0.5 * die_h_;
    std::mt19937 rng(1);
    double sigma = 0.001 * std::min(die_w_, die_h_);
    std::normal_distribution<double> noise(0.0, sigma);
    for (size_t i = 0; i < num_movable_nodes_; i++) {
        x_[i] = center_x + noise(rng);
        y_[i] = center_y + noise(rng);
    }

    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const FlatPlacementBins& bins = density_manager_->flat_placement_bins();
    for (const DensitySystem& sys : systems_) {
        std::vector<double> cdf;
        cdf.reserve(num_density_manager_bins_);
        double total = 0.0;
        std::vector<FlatPlacementBinId> ids;
        for (FlatPlacementBinId bin_id : bins.bins()) {
            double weight = 0.0;
            if (size_t(bin_id) < sys.bin_capacity.size())
                weight = std::max(0.0, sys.bin_capacity[size_t(bin_id)]);
            total += weight;
            cdf.push_back(total);
            ids.push_back(bin_id);
        }
        for (size_t inst = sys.num_block_insts; inst < sys.inst_node.size(); inst++) {
            int node = sys.inst_node[inst];
            if (ids.empty() || total <= 0.0) {
                x_[static_cast<size_t>(node)] = center_x;
                y_[static_cast<size_t>(node)] = center_y;
                continue;
            }
            double pick = uni(rng) * total;
            auto found = std::lower_bound(cdf.begin(), cdf.end(), pick);
            size_t which = static_cast<size_t>(std::distance(cdf.begin(), found));
            if (which >= ids.size())
                which = ids.size() - 1;
            const vtr::Rect<double>& region = bins.bin_region(ids[which]);
            x_[static_cast<size_t>(node)] = region.xmin() + uni(rng) * std::max(0.0, region.width());
            y_[static_cast<size_t>(node)] = region.ymin() + uni(rng) * std::max(0.0, region.height());
        }
    }
    clamp_to_device(x_, y_);
}

void EPlaceSolver::update_wl_precond() {
    std::fill(wl_precond_.begin(), wl_precond_.end(), 0.0);
    for (size_t net = 0; net < net_id_.size(); net++) {
        int begin = net_pin_start_[net];
        int end = net_pin_start_[net + 1];
        int degree = end - begin;
        if (degree < 2 || net_weight_[net] == 0.0)
            continue;
        double share = net_weight_[net] / static_cast<double>(degree - 1);
        for (int pin = begin; pin < end; pin++)
            wl_precond_[static_cast<size_t>(net_pin_node_[pin])] += share;
    }
    for (const TimingConnection& conn : timing_conns_) {
        double share = 0.5 * (conn.weight_x + conn.weight_y);
        wl_precond_[static_cast<size_t>(conn.driver_node)] += share;
        wl_precond_[static_cast<size_t>(conn.sink_node)] += share;
    }
    for (DensitySystem& sys : systems_) {
        double sum = 0.0;
        for (size_t i = 0; i < sys.num_block_insts; i++)
            sum += wl_precond_[static_cast<size_t>(sys.inst_node[i])];
        sys.weight = sum;
        sys.wl_precond_mean = sys.num_block_insts > 0 ? sum / static_cast<double>(sys.num_block_insts) : 1.0;
        if (!(sys.wl_precond_mean > 0.0))
            sys.wl_precond_mean = 1.0;
    }
}

void EPlaceSolver::update_gamma() {
    double base = 0.5 * base_gamma_coeff_ * (bin_w_ + bin_h_);
    double slope = 2.0 / (1.0 - stop_overflow_);
    double intercept = 1.0 - slope;
    double numer = 0.0;
    double denom = 0.0;
    if (systems_.empty()) {
        gamma_ = std::max(base, 1e-3);
        return;
    }
    for (const DensitySystem& sys : systems_) {
        double weight = sys.weight > 0.0 ? sys.weight : 1.0;
        double factor = std::pow(10.0, slope * clamp_double(sys.overflow, 0.0, 1.0) + intercept);
        numer += weight * base * factor;
        denom += weight;
    }
    gamma_ = std::max(denom > 0.0 ? numer / denom : base, 1e-3);
}

void EPlaceSolver::update_overflow() {
    int grid_w = static_cast<int>(device_grid_width_);
    int grid_h = static_cast<int>(device_grid_height_);
    double numer = 0.0;
    double denom = 0.0;
    for (DensitySystem& sys : systems_) {
        std::fill(sys.bin_utilization.begin(), sys.bin_utilization.end(), 0.0);
        for (size_t i = 0; i < sys.num_block_insts; i++) {
            int node = sys.inst_node[i];
            int tx = static_cast<int>(std::floor(x_[static_cast<size_t>(node)]));
            int ty = static_cast<int>(std::floor(y_[static_cast<size_t>(node)]));
            tx = std::max(0, std::min(grid_w - 1, tx));
            ty = std::max(0, std::min(grid_h - 1, ty));
            int bin_index = tile_bin_[static_cast<size_t>(ty) * static_cast<size_t>(grid_w) + static_cast<size_t>(tx)];
            if (bin_index < 0 || static_cast<size_t>(bin_index) >= sys.bin_utilization.size())
                continue;
            sys.bin_utilization[static_cast<size_t>(bin_index)] += sys.inst_mass[i];
        }
        double overflow_mass = 0.0;
        for (size_t bin = 0; bin < sys.bin_utilization.size() && bin < sys.bin_capacity.size(); bin++) {
            double limit = sys.bin_capacity[bin] * sys.capacity_scale;
            overflow_mass += std::max(0.0, sys.bin_utilization[bin] - limit);
        }
        sys.overflow = sys.total_movable_mass > 0.0 ? overflow_mass / sys.total_movable_mass : 0.0;
        double weight = sys.weight > 0.0 ? sys.weight : sys.total_movable_mass;
        numer += weight * sys.overflow;
        denom += weight;
    }
    avg_overflow_ = denom > 0.0 ? numer / denom : 0.0;
    if (avg_overflow_ < best_overflow_ - 1e-5) {
        best_overflow_ = avg_overflow_;
        num_stalled_iters_ = 0;
    } else if (total_num_iters_ > 0) {
        num_stalled_iters_++;
    }
}

void EPlaceSolver::initialize_lambdas() {
    if (systems_.empty()) {
        lambda_step_ = 0.0;
        return;
    }
    // Energy of the initial placement, then the quadratic coefficient, then
    // the gradient of phi + 0.5 * cs * phi^2 with the multipliers set to one.
    for (DensitySystem& sys : systems_)
        sys.cs = 0.0;
    compute_density_terms(x_, y_, false);
    for (DensitySystem& sys : systems_) {
        sys.phi_0 = std::max(sys.phi, 1e-12);
        sys.cs = lambda_beta_ / sys.phi_0;
    }
    compute_density_terms(x_, y_, false);
    compute_wirelength_terms(x_, y_);

    double wl_l1 = l1_of(wl_grad_x_, wl_grad_y_, num_var_nodes_);
    std::vector<double> subgrad_hat(systems_.size(), 0.0);
    std::vector<double> density_l1(systems_.size(), 0.0);
    double dot = 0.0;
    for (size_t s = 0; s < systems_.size(); s++) {
        DensitySystem& sys = systems_[s];
        double phi_hat = sys.phi / sys.phi_0;
        subgrad_hat[s] = phi_hat + 0.5 * lambda_beta_ * phi_hat * phi_hat;
        double norm = 0.0;
        for (int node_id : sys.inst_node) {
            size_t node = static_cast<size_t>(node_id);
            norm += std::abs(density_grad_x_[node]) + std::abs(density_grad_y_[node]);
        }
        density_l1[s] = norm;
        dot += norm * subgrad_hat[s];
    }
    double coef = (dot > 1e-18 && wl_l1 > 0.0) ? lambda_eta_ * wl_l1 / dot : 0.0;
    for (size_t s = 0; s < systems_.size(); s++)
        systems_[s].lambda = std::max(0.0, subgrad_hat[s] * coef);

    std::vector<double> lambdas;
    lambdas.reserve(systems_.size());
    for (const DensitySystem& sys : systems_)
        lambdas.push_back(sys.lambda);
    lambda_step_ = (lambda_alpha_low_ - 1.0) * l2_of_scalars(lambdas);
}

void EPlaceSolver::initialize_nesterov() {
    clamp_to_device(x_, y_);
    major_x_ = x_;
    major_y_ = y_;
    evaluate(x_, y_, grad_x_, grad_y_);
    nesterov_a_ = 1.0;

    // Barzilai-Borwein step from a short unclamped probe, as in ePlace.
    constexpr double kProbe = 0.1;
    for (size_t i = 0; i < num_var_nodes_; i++) {
        cand_x_[i] = x_[i] - kProbe * grad_x_[i];
        cand_y_[i] = y_[i] - kProbe * grad_y_[i];
    }
    for (size_t i = num_var_nodes_; i < num_nodes_; i++) {
        cand_x_[i] = x_[i];
        cand_y_[i] = y_[i];
    }
    cand_grad_x_ = grad_x_;
    cand_grad_y_ = grad_y_;
    evaluate(cand_x_, cand_y_, grad_x_, grad_y_);
    double numer = 0.0;
    double denom = 0.0;
    for (size_t i = 0; i < num_var_nodes_; i++) {
        double dvx = cand_x_[i] - x_[i];
        double dvy = cand_y_[i] - y_[i];
        double dgx = grad_x_[i] - cand_grad_x_[i];
        double dgy = grad_y_[i] - cand_grad_y_[i];
        numer += dvx * dvx + dvy * dvy;
        denom += dgx * dgx + dgy * dgy;
    }
    grad_x_ = cand_grad_x_;
    grad_y_ = cand_grad_y_;
    step_size_ = (denom > 0.0 && numer > 0.0) ? std::sqrt(numer / denom) : 0.1;
    step_size_ = clamp_double(step_size_, 1e-8, 1e4);
    nesterov_initialized_ = true;
    grad_is_stale_ = false;
}

void EPlaceSolver::solve(unsigned iteration, PartialPlacement& p_placement) {
    if (num_movable_nodes_ == 0) {
        converged_ = true;
        store_solution(p_placement);
        return;
    }
    if (converged_) {
        store_solution(p_placement);
        return;
    }

    if (iteration == 0) {
        initialize_placement(p_placement);
        update_overflow();
        update_wl_precond();
        update_gamma();
        initialize_lambdas();
        if (log_verbosity_ >= 20)
            check_gradients();
        initialize_nesterov();
        run_stage(0);
    } else {
        update_timing_connections(p_placement);
        update_wl_precond();
        update_gamma();
        grad_is_stale_ = true;
        run_stage(iteration);
        if (total_num_iters_ >= min_num_iters_ && avg_overflow_ <= stop_overflow_)
            converged_ = true;
    }
    if (total_num_iters_ >= max_num_iters_ || num_stalled_iters_ >= max_stalled_iters_)
        converged_ = true;
    store_solution(p_placement);
}

void EPlaceSolver::run_stage(unsigned stage) {
    num_stages_++;
    unsigned ran = 0;
    unsigned limit = stage == 0 ? max_num_iters_ : stage_num_iters_;
    while (ran < limit && !converged_) {
        if (total_num_iters_ >= max_num_iters_) {
            converged_ = true;
            break;
        }
        if (total_num_iters_ >= min_num_iters_ && num_stalled_iters_ >= max_stalled_iters_) {
            converged_ = true;
            break;
        }
        if (stage == 0 && total_num_iters_ >= min_num_iters_ && avg_overflow_ <= first_stage_overflow_)
            break;
        if (stage > 0 && total_num_iters_ >= min_num_iters_ && avg_overflow_ <= stop_overflow_) {
            converged_ = true;
            break;
        }
        nesterov_step();
        ran++;
    }
    if (log_verbosity_ >= 1) {
        VTR_LOG("\tePlace stage %u: %u steps (total %u), overflow %.4f, gamma %.4f, step %.4g\n",
                stage,
                ran,
                total_num_iters_,
                avg_overflow_,
                gamma_,
                step_size_);
    }
}

void EPlaceSolver::nesterov_step() {
    if (!nesterov_initialized_ || grad_is_stale_) {
        clamp_to_device(x_, y_);
        evaluate(x_, y_, grad_x_, grad_y_);
        grad_is_stale_ = false;
    }

    double a_next = (1.0 + std::sqrt(4.0 * nesterov_a_ * nesterov_a_ + 1.0)) / 2.0;
    double coef = (nesterov_a_ - 1.0) / a_next;
    double alpha = step_size_;
    for (unsigned attempt = 0; attempt < max_backtracks_; attempt++) {
        for (size_t i = 0; i < num_var_nodes_; i++) {
            cand_major_x_[i] = x_[i] - alpha * grad_x_[i];
            cand_major_y_[i] = y_[i] - alpha * grad_y_[i];
            cand_x_[i] = cand_major_x_[i] + coef * (cand_major_x_[i] - major_x_[i]);
            cand_y_[i] = cand_major_y_[i] + coef * (cand_major_y_[i] - major_y_[i]);
        }
        for (size_t i = num_var_nodes_; i < num_nodes_; i++) {
            cand_major_x_[i] = x_[i];
            cand_major_y_[i] = y_[i];
            cand_x_[i] = x_[i];
            cand_y_[i] = y_[i];
        }
        clamp_to_device(cand_x_, cand_y_);
        evaluate(cand_x_, cand_y_, cand_grad_x_, cand_grad_y_);

        double numer = 0.0;
        double denom = 0.0;
        for (size_t i = 0; i < num_var_nodes_; i++) {
            double dvx = cand_x_[i] - x_[i];
            double dvy = cand_y_[i] - y_[i];
            double dgx = cand_grad_x_[i] - grad_x_[i];
            double dgy = cand_grad_y_[i] - grad_y_[i];
            numer += dvx * dvx + dvy * dvy;
            denom += dgx * dgx + dgy * dgy;
        }
        double alpha_next = (denom > 0.0 && numer > 0.0) ? std::sqrt(numer / denom) : alpha;
        if (!std::isfinite(alpha_next))
            alpha_next = alpha;
        alpha_next = clamp_double(alpha_next, 1e-8, 1e4);
        bool accept = alpha_next > 0.95 * alpha || attempt + 1 >= max_backtracks_;
        alpha = alpha_next;
        if (accept)
            break;
    }

    major_x_ = cand_major_x_;
    major_y_ = cand_major_y_;
    x_ = cand_x_;
    y_ = cand_y_;
    grad_x_ = cand_grad_x_;
    grad_y_ = cand_grad_y_;
    nesterov_a_ = a_next;
    step_size_ = alpha;
    total_num_iters_++;

    update_lambdas();
    update_overflow();
    if (routing_enabled_ && !routing_active_ && avg_overflow_ <= route_start_overflow_) {
        routing_active_ = true;
        routing_start_iter_ = static_cast<int>(total_num_iters_);
        routing_overflow_at_start_ = avg_overflow_;
        std::fill(route_mult_h_.begin(), route_mult_h_.end(), 0.0);
        std::fill(route_mult_v_.begin(), route_mult_v_.end(), 0.0);
        grad_is_stale_ = true;
        if (log_verbosity_ >= 1) {
            VTR_LOG("\tePlace routability penalty enabled at iteration %u (overflow %.4f)\n",
                    total_num_iters_,
                    avg_overflow_);
        }
    }
    if (routing_active_)
        update_routing_multipliers();
    update_gamma();

    if (log_verbosity_ >= 10 || (log_verbosity_ >= 1 && total_num_iters_ % 25 == 0)) {
        VTR_LOG("\t\tePlace iter %u: overflow %.4f, gamma %.4f, wl %.6g, timing %.6g, route %.6g, step %.4g\n",
                total_num_iters_,
                avg_overflow_,
                gamma_,
                last_terms_.wirelength,
                last_terms_.timing,
                last_terms_.routability,
                step_size_);
    }
}

void EPlaceSolver::update_lambdas() {
    if (systems_.empty() || !(lambda_step_ > 0.0))
        return;
    std::vector<double> subgrad(systems_.size(), 0.0);
    for (size_t s = 0; s < systems_.size(); s++) {
        double phi_hat = systems_[s].phi / systems_[s].phi_0;
        subgrad[s] = phi_hat + 0.5 * lambda_beta_ * phi_hat * phi_hat;
    }
    double norm = l2_of_scalars(subgrad);
    if (!(norm > 0.0))
        return;
    for (size_t s = 0; s < systems_.size(); s++)
        systems_[s].lambda = std::max(0.0, systems_[s].lambda + lambda_step_ * subgrad[s] / norm);

    double rate = std::log(lambda_beta_ * norm);
    if (rate < 0.0)
        rate = 0.0;
    rate = rate / (1.0 + rate);
    rate = rate * (lambda_alpha_high_ - lambda_alpha_low_) + lambda_alpha_low_;
    lambda_step_ *= rate;
}

void EPlaceSolver::update_routing_multipliers() {
    compute_routing_demand(x_, y_);
    double overflow_demand = 0.0;
    double total_cap = 0.0;
    routing_max_util_ = 0.0;
    auto update_one = [&](std::vector<double>& demand,
                          std::vector<double>& mult,
                          std::vector<double>& price,
                          const std::vector<double>& cap) {
        for (size_t i = 0; i < demand.size(); i++) {
            if (!(cap[i] > 0.0)) {
                price[i] = 0.0;
                continue;
            }
            double util = demand[i] / cap[i];
            routing_max_util_ = std::max(routing_max_util_, util);
            double violation = util - 1.0;
            mult[i] = clamp_double(mult[i] + route_mult_step_ * violation, 0.0, route_mult_max_);
            // Cap the quadratic term so one pathological bin cannot dominate.
            double extra = route_rho_ * std::min(std::max(0.0, violation), 5.0);
            price[i] = mult[i] + extra;
            overflow_demand += std::max(0.0, demand[i] - cap[i]);
            total_cap += cap[i];
        }
    };
    update_one(route_demand_h_, route_mult_h_, route_price_h_, route_cap_h_);
    update_one(route_demand_v_, route_mult_v_, route_price_v_, route_cap_v_);
    routing_overflow_ = total_cap > 0.0 ? overflow_demand / total_cap : 0.0;
}

void EPlaceSolver::store_solution(PartialPlacement& p_placement) const {
    double xmax = std::max(1e-4, die_w_ - 1e-4);
    double ymax = std::max(1e-4, die_h_ - 1e-4);
    for (size_t i = 0; i < movable_node_blk_.size(); i++) {
        APBlockId blk_id = movable_node_blk_[i];
        p_placement.block_x_locs[blk_id] = clamp_double(x_[i], 1e-4, xmax);
        p_placement.block_y_locs[blk_id] = clamp_double(y_[i], 1e-4, ymax);
        if (p_placement.block_layer_nums[blk_id] < 0.0)
            p_placement.block_layer_nums[blk_id] = 0.0;
    }
    for (size_t i = 0; i < fixed_node_blk_.size(); i++) {
        APBlockId blk_id = fixed_node_blk_[i];
        size_t node = num_var_nodes_ + i;
        if (p_placement.block_x_locs[blk_id] < 0.0)
            p_placement.block_x_locs[blk_id] = clamp_double(x_[node], 1e-4, xmax);
        if (p_placement.block_y_locs[blk_id] < 0.0)
            p_placement.block_y_locs[blk_id] = clamp_double(y_[node], 1e-4, ymax);
    }
}

void EPlaceSolver::evaluate(const std::vector<double>& x,
                            const std::vector<double>& y,
                            std::vector<double>& grad_x,
                            std::vector<double>& grad_y) {
    last_terms_ = compute_wirelength_terms(x, y);
    compute_density_terms(x, y, true);

    std::fill(precond_.begin(), precond_.end(), 0.0);
    for (DensitySystem& sys : systems_) {
        double density_l1 = 0.0;
        double wire_l1 = 0.0;
        for (int node_id : sys.inst_node) {
            size_t node = static_cast<size_t>(node_id);
            density_l1 += std::abs(density_grad_x_[node]) + std::abs(density_grad_y_[node]);
            wire_l1 += std::abs(wl_grad_x_[node]) + std::abs(wl_grad_y_[node]);
        }
        double ratio = wire_l1 > 1e-12 ? density_l1 / wire_l1 : 1.0;
        if (ratio < 1.0)
            ratio = 1.0;
        double lambda = std::max(sys.lambda, 1e-12);
        sys.precond_ratio = ratio;
        double alpha = ratio / lambda * sys.wl_precond_mean;
        for (size_t inst = 0; inst < sys.inst_node.size(); inst++) {
            size_t node = static_cast<size_t>(sys.inst_node[inst]);
            precond_[node] += sys.inst_area[inst] * lambda * alpha;
        }
    }

    for (size_t i = 0; i < num_var_nodes_; i++) {
        double scale = wl_precond_[i] + precond_[i];
        if (scale < 1.0)
            scale = 1.0;
        grad_x[i] = (wl_grad_x_[i] + density_grad_x_[i]) / scale;
        grad_y[i] = (wl_grad_y_[i] + density_grad_y_[i]) / scale;
        if (!std::isfinite(grad_x[i]) || !std::isfinite(grad_y[i])) {
            VPR_FATAL_ERROR(VPR_ERROR_AP,
                            "ePlace gradient became non-finite at node %zu.",
                            i);
        }
    }
    for (size_t i = num_var_nodes_; i < num_nodes_; i++) {
        grad_x[i] = 0.0;
        grad_y[i] = 0.0;
    }
    total_num_evals_++;
}

EPlaceSolver::ObjectiveTerms EPlaceSolver::compute_wirelength_terms(const std::vector<double>& x,
                                                                    const std::vector<double>& y) {
    std::fill(wl_grad_x_.begin(), wl_grad_x_.end(), 0.0);
    std::fill(wl_grad_y_.begin(), wl_grad_y_.end(), 0.0);
    ObjectiveTerms terms;
    double inv_gamma = 1.0 / gamma_;
    bool use_wa = wl_model_ == e_ap_eplace_wl_model::WA;

    for (size_t net = 0; net < net_id_.size(); net++) {
        int begin = net_pin_start_[net];
        int end = net_pin_start_[net + 1];
        int degree = end - begin;
        double weight = net_weight_[net];
        if (degree < 2 || weight == 0.0)
            continue;

        double xmax = -std::numeric_limits<double>::infinity();
        double xmin = std::numeric_limits<double>::infinity();
        double ymax = xmax;
        double ymin = xmin;
        for (int pin = begin; pin < end; pin++) {
            size_t node = static_cast<size_t>(net_pin_node_[pin]);
            xmax = std::max(xmax, x[node]);
            xmin = std::min(xmin, x[node]);
            ymax = std::max(ymax, y[node]);
            ymin = std::min(ymin, y[node]);
        }
        double sum_pos_x = 0.0, sum_neg_x = 0.0, sum_pos_y = 0.0, sum_neg_y = 0.0;
        double mean_pos_x = 0.0, mean_neg_x = 0.0, mean_pos_y = 0.0, mean_neg_y = 0.0;
        for (int pin = begin; pin < end; pin++) {
            size_t node = static_cast<size_t>(net_pin_node_[pin]);
            size_t local = static_cast<size_t>(pin - begin);
            double epx = std::exp((x[node] - xmax) * inv_gamma);
            double enx = std::exp((xmin - x[node]) * inv_gamma);
            double epy = std::exp((y[node] - ymax) * inv_gamma);
            double eny = std::exp((ymin - y[node]) * inv_gamma);
            exp_pos_x_[local] = epx;
            exp_neg_x_[local] = enx;
            exp_pos_y_[local] = epy;
            exp_neg_y_[local] = eny;
            sum_pos_x += epx;
            sum_neg_x += enx;
            sum_pos_y += epy;
            sum_neg_y += eny;
            mean_pos_x += x[node] * epx;
            mean_neg_x += x[node] * enx;
            mean_pos_y += y[node] * epy;
            mean_neg_y += y[node] * eny;
        }
        double wx_pos = mean_pos_x / sum_pos_x;
        double wx_neg = mean_neg_x / sum_neg_x;
        double wy_pos = mean_pos_y / sum_pos_y;
        double wy_neg = mean_neg_y / sum_neg_y;
        if (use_wa) {
            terms.wirelength += weight * ((wx_pos - wx_neg) + (wy_pos - wy_neg));
        } else {
            terms.wirelength += weight * ((xmax - xmin) + gamma_ * (std::log(sum_pos_x) + std::log(sum_neg_x))
                                          + (ymax - ymin) + gamma_ * (std::log(sum_pos_y) + std::log(sum_neg_y)));
        }
        for (int pin = begin; pin < end; pin++) {
            size_t node = static_cast<size_t>(net_pin_node_[pin]);
            size_t local = static_cast<size_t>(pin - begin);
            double gx;
            double gy;
            if (use_wa) {
                double pos_x = exp_pos_x_[local] / sum_pos_x;
                double neg_x = exp_neg_x_[local] / sum_neg_x;
                double pos_y = exp_pos_y_[local] / sum_pos_y;
                double neg_y = exp_neg_y_[local] / sum_neg_y;
                gx = pos_x * (1.0 + (x[node] - wx_pos) * inv_gamma) - neg_x * (1.0 - (x[node] - wx_neg) * inv_gamma);
                gy = pos_y * (1.0 + (y[node] - wy_pos) * inv_gamma) - neg_y * (1.0 - (y[node] - wy_neg) * inv_gamma);
            } else {
                gx = exp_pos_x_[local] / sum_pos_x - exp_neg_x_[local] / sum_neg_x;
                gy = exp_pos_y_[local] / sum_pos_y - exp_neg_y_[local] / sum_neg_y;
            }
            wl_grad_x_[node] += weight * gx;
            wl_grad_y_[node] += weight * gy;
        }
    }

    for (const TimingConnection& conn : timing_conns_) {
        size_t driver = static_cast<size_t>(conn.driver_node);
        size_t sink = static_cast<size_t>(conn.sink_node);
        auto add_axis = [&](double delta, double weight, bool x_axis) {
            if (weight == 0.0 || !std::isfinite(delta))
                return;
            double z = delta / (2.0 * gamma_);
            double deriv;
            double value;
            if (z > 40.0) {
                deriv = 1.0;
                value = std::abs(delta);
            } else if (z < -40.0) {
                deriv = -1.0;
                value = std::abs(delta);
            } else if (use_wa) {
                double th = std::tanh(z);
                double sech = 1.0 / std::cosh(z);
                deriv = th + z * sech * sech;
                value = delta * th;
            } else {
                deriv = std::tanh(z);
                double abs_delta = std::abs(delta);
                value = abs_delta + 2.0 * gamma_ * std::log1p(std::exp(-abs_delta * inv_gamma));
            }
            terms.timing += weight * value;
            if (x_axis) {
                wl_grad_x_[sink] += weight * deriv;
                wl_grad_x_[driver] -= weight * deriv;
            } else {
                wl_grad_y_[sink] += weight * deriv;
                wl_grad_y_[driver] -= weight * deriv;
            }
        };
        add_axis(x[sink] - x[driver], conn.weight_x, true);
        add_axis(y[sink] - y[driver], conn.weight_y, false);
    }

    if (routing_active_) {
        bool any_price = false;
        for (double price : route_price_h_) {
            if (price > 0.0) {
                any_price = true;
                break;
            }
        }
        if (!any_price) {
            for (double price : route_price_v_) {
                if (price > 0.0) {
                    any_price = true;
                    break;
                }
            }
        }
        int grid_w = static_cast<int>(device_grid_width_);
        int grid_h = static_cast<int>(device_grid_height_);
        if (any_price) {
            for (size_t net = 0; net < net_id_.size(); net++) {
                int begin = net_pin_start_[net];
                int end = net_pin_start_[net + 1];
                int degree = end - begin;
                double amount = routability_weight_ * net_weights_[net_id_[net]] * net_wire_factor_[net];
                if (degree < 2 || amount == 0.0)
                    continue;
                double xl = std::numeric_limits<double>::infinity();
                double xh = -xl;
                double yl = xl;
                double yh = xh;
                for (int pin = begin; pin < end; pin++) {
                    size_t node = static_cast<size_t>(net_pin_node_[pin]);
                    xl = std::min(xl, x[node]);
                    xh = std::max(xh, x[node]);
                    yl = std::min(yl, y[node]);
                    yh = std::max(yh, y[node]);
                }
                double hd = (yh - yl) + route_wire_pitch_;
                double wd = (xh - xl) + route_wire_pitch_;
                BoxDeriv horiz = integrate_price(route_price_h_, grid_w, grid_h, xl, xh, yl - 0.5 * route_wire_pitch_, yh + 0.5 * route_wire_pitch_);
                BoxDeriv vert = integrate_price(route_price_v_, grid_w, grid_h, xl - 0.5 * route_wire_pitch_, xh + 0.5 * route_wire_pitch_, yl, yh);
                terms.routability += amount * (horiz.integral / hd + vert.integral / wd);

                // Leibniz rule on the box, plus the dependence of the
                // perpendicular span that the demand is normalized by.
                double gxl = amount * (horiz.d_xl / hd + (vert.d_xl / wd + vert.integral / (wd * wd)));
                double gxh = amount * (horiz.d_xh / hd + (vert.d_xh / wd - vert.integral / (wd * wd)));
                double gyl = amount * ((horiz.d_yl / hd + horiz.integral / (hd * hd)) + vert.d_yl / wd);
                double gyh = amount * ((horiz.d_yh / hd - horiz.integral / (hd * hd)) + vert.d_yh / wd);

                double sum_pos_x = 0.0, sum_neg_x = 0.0, sum_pos_y = 0.0, sum_neg_y = 0.0;
                for (int pin = begin; pin < end; pin++) {
                    size_t node = static_cast<size_t>(net_pin_node_[pin]);
                    size_t local = static_cast<size_t>(pin - begin);
                    exp_pos_x_[local] = std::exp((x[node] - xh) * inv_gamma);
                    exp_neg_x_[local] = std::exp((xl - x[node]) * inv_gamma);
                    exp_pos_y_[local] = std::exp((y[node] - yh) * inv_gamma);
                    exp_neg_y_[local] = std::exp((yl - y[node]) * inv_gamma);
                    sum_pos_x += exp_pos_x_[local];
                    sum_neg_x += exp_neg_x_[local];
                    sum_pos_y += exp_pos_y_[local];
                    sum_neg_y += exp_neg_y_[local];
                }
                for (int pin = begin; pin < end; pin++) {
                    size_t node = static_cast<size_t>(net_pin_node_[pin]);
                    size_t local = static_cast<size_t>(pin - begin);
                    wl_grad_x_[node] += gxl * (exp_neg_x_[local] / sum_neg_x) + gxh * (exp_pos_x_[local] / sum_pos_x);
                    wl_grad_y_[node] += gyl * (exp_neg_y_[local] / sum_neg_y) + gyh * (exp_pos_y_[local] / sum_pos_y);
                }
            }
        }
    }
    return terms;
}

void EPlaceSolver::compute_density_terms(const std::vector<double>& x,
                                         const std::vector<double>& y,
                                         bool use_lambdas) {
    std::fill(density_grad_x_.begin(), density_grad_x_.end(), 0.0);
    std::fill(density_grad_y_.begin(), density_grad_y_.end(), 0.0);
    for (DensitySystem& sys : systems_) {
        compute_electrostatics(sys, x, y);
        double factor = (use_lambdas ? sys.lambda : 1.0) * (1.0 + sys.cs * sys.phi);
        if (factor == 0.0)
            continue;
        for (size_t inst = 0; inst < sys.inst_node.size(); inst++) {
            int node = sys.inst_node[inst];
            double half_w = sys.inst_half_w[inst];
            double half_h = sys.inst_half_h[inst];
            double cx = x[static_cast<size_t>(node)];
            double cy = y[static_cast<size_t>(node)];
            // Spread the overlap of the stretched cell, reflecting whatever
            // hangs off the die back inside. Reflected charge adds to the
            // density and subtracts from the force, which is the Neumann
            // boundary expressed on the cell.
            std::fill(ov_x_dens_.begin(), ov_x_dens_.end(), 0.0);
            std::fill(ov_x_force_.begin(), ov_x_force_.end(), 0.0);
            std::fill(ov_y_dens_.begin(), ov_y_dens_.end(), 0.0);
            std::fill(ov_y_force_.begin(), ov_y_force_.end(), 0.0);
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
                    double out_hi = std::min(hi, 0.0);
                    double ra = std::max(0.0, -out_hi);
                    double rb = std::min(die, -lo);
                    if (rb > ra)
                        add(ra, rb, -1.0);
                }
                if (hi > die) {
                    double out_lo = std::max(lo, die);
                    double ra = std::max(0.0, 2.0 * die - hi);
                    double rb = std::min(die, 2.0 * die - out_lo);
                    if (rb > ra)
                        add(ra, rb, -1.0);
                }
            };
            paint(ov_x_dens_, ov_x_force_, cx - half_w, cx + half_w, die_w_, bin_w_);
            paint(ov_y_dens_, ov_y_force_, cy - half_h, cy + half_h, die_h_, bin_h_);
            double force_x = 0.0;
            double force_y = 0.0;
            for (size_t ix = 0; ix < num_bins_x_; ix++) {
                if (ov_x_dens_[ix] == 0.0 && ov_x_force_[ix] == 0.0)
                    continue;
                for (size_t iy = 0; iy < num_bins_y_; iy++) {
                    if (ov_y_dens_[iy] == 0.0 && ov_y_force_[iy] == 0.0)
                        continue;
                    size_t index = iy * num_bins_x_ + ix;
                    force_x += ov_x_force_[ix] * ov_y_dens_[iy] * sys.field_x[index];
                    force_y += ov_x_dens_[ix] * ov_y_force_[iy] * sys.field_y[index];
                }
            }
            double scale = factor * sys.inst_charge_density[inst];
            density_grad_x_[static_cast<size_t>(node)] -= scale * force_x;
            density_grad_y_[static_cast<size_t>(node)] -= scale * force_y;
        }
    }
}

void EPlaceSolver::compute_electrostatics(DensitySystem& sys,
                                          const std::vector<double>& x,
                                          const std::vector<double>& y) {
    const size_t mx = num_bins_x_;
    const size_t ny = num_bins_y_;
    const double bin_area = bin_w_ * bin_h_;
    sys.density_map = sys.fixed_map;

    // Fixed blocks are deposited here because their coordinates are only
    // known after initialization. Their charge is not a variable.
    const FlatPlacementMassCalculator& mass_calc = density_manager_->mass_calculator();
    for (size_t i = 0; i < fixed_node_blk_.size(); i++) {
        double mass = mass_calc.get_block_mass(fixed_node_blk_[i]).get_dim_val(sys.dim);
        if (mass <= 0.0)
            continue;
        double area = mass / sys.max_capacity_density;
        double side = std::sqrt(std::max(area, 1e-12));
        double half_w = 0.5 * std::max(std::sqrt(2.0) * bin_w_, side);
        double half_h = 0.5 * std::max(std::sqrt(2.0) * bin_h_, side);
        double weight = area / ((2.0 * half_w) * (2.0 * half_h));
        size_t node = num_var_nodes_ + i;
        double cx = x[node];
        double cy = y[node];
        int ix0 = std::max(0, static_cast<int>(std::floor((cx - half_w) / bin_w_)));
        int ix1 = std::min(static_cast<int>(mx) - 1, static_cast<int>(std::floor((cx + half_w) / bin_w_)));
        int iy0 = std::max(0, static_cast<int>(std::floor((cy - half_h) / bin_h_)));
        int iy1 = std::min(static_cast<int>(ny) - 1, static_cast<int>(std::floor((cy + half_h) / bin_h_)));
        for (int iy = iy0; iy <= iy1; iy++) {
            double yov = std::min(cy + half_h, (iy + 1) * bin_h_) - std::max(cy - half_h, iy * bin_h_);
            if (yov <= 0.0)
                continue;
            for (int ix = ix0; ix <= ix1; ix++) {
                double xov = std::min(cx + half_w, (ix + 1) * bin_w_) - std::max(cx - half_w, ix * bin_w_);
                if (xov <= 0.0)
                    continue;
                sys.density_map[static_cast<size_t>(iy) * mx + static_cast<size_t>(ix)] += weight * xov * yov / bin_area;
            }
        }
    }
    for (double& value : sys.density_map)
        value = std::min(value, 1.0);

    for (size_t inst = 0; inst < sys.inst_node.size(); inst++) {
        size_t node = static_cast<size_t>(sys.inst_node[inst]);
        double half_w = sys.inst_half_w[inst];
        double half_h = sys.inst_half_h[inst];
        double weight = sys.inst_charge_density[inst];
        double cx = x[node];
        double cy = y[node];
        std::fill(ov_x_dens_.begin(), ov_x_dens_.end(), 0.0);
        std::fill(ov_y_dens_.begin(), ov_y_dens_.end(), 0.0);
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
        cover(ov_x_dens_, cx - half_w, cx + half_w, die_w_, bin_w_);
        cover(ov_y_dens_, cy - half_h, cy + half_h, die_h_, bin_h_);
        for (size_t ix = 0; ix < mx; ix++) {
            if (ov_x_dens_[ix] == 0.0)
                continue;
            for (size_t iy = 0; iy < ny; iy++) {
                if (ov_y_dens_[iy] == 0.0)
                    continue;
                sys.density_map[iy * mx + ix] += weight * ov_x_dens_[ix] * ov_y_dens_[iy] / bin_area;
            }
        }
    }

    // DCT along x, then along y. A[u, v] = sum rho cos(pi u (i+1/2)/M) cos(pi v (j+1/2)/N).
    for (size_t iy = 0; iy < ny; iy++) {
        for (size_t ix = 0; ix < mx; ix++)
            line_in_[ix] = sys.density_map[iy * mx + ix];
        dct_x_.forward(line_in_.data(), line_out_.data());
        for (size_t ix = 0; ix < mx; ix++)
            spectral_tmp_[iy * mx + ix] = line_out_[ix];
    }
    for (size_t iu = 0; iu < mx; iu++) {
        for (size_t iy = 0; iy < ny; iy++)
            line_in_[iy] = spectral_tmp_[iy * mx + iu];
        dct_y_.forward(line_in_.data(), line_out_.data());
        for (size_t iv = 0; iv < ny; iv++)
            spectral_[iv * mx + iu] = line_out_[iv];
    }

    double energy = 0.0;
    for (size_t iv = 0; iv < ny; iv++) {
        for (size_t iu = 0; iu < mx; iu++) {
            size_t index = iv * mx + iu;
            double cu = iu == 0 ? 1.0 : 2.0;
            double cv = iv == 0 ? 1.0 : 2.0;
            double coeff = spectral_[index] * cu * cv / static_cast<double>(mx * ny);
            spectral_[index] = coeff;
            if (iu == 0 && iv == 0) {
                field_x_coeff_[index] = 0.0;
                field_y_coeff_[index] = 0.0;
                continue;
            }
            double wu = kPi * static_cast<double>(iu) / (static_cast<double>(mx) * bin_w_);
            double wv = kPi * static_cast<double>(iv) / (static_cast<double>(ny) * bin_h_);
            double denom = wu * wu + wv * wv;
            field_x_coeff_[index] = coeff * wu / denom;
            field_y_coeff_[index] = coeff * wv / denom;
            double eu = iu == 0 ? 1.0 : 0.5;
            double ev = iv == 0 ? 1.0 : 0.5;
            energy += coeff * coeff / denom * (static_cast<double>(mx) * eu) * (static_cast<double>(ny) * ev);
        }
    }
    sys.phi = std::max(0.0, 0.5 * bin_area * energy);

    // Ex = sum coeff * sin(pi u (i+1/2)/M) * cos(pi v (j+1/2)/N), and Ey swaps sin/cos.
    for (size_t iv = 0; iv < ny; iv++) {
        for (size_t iu = 0; iu < mx; iu++)
            line_in_[iu] = field_x_coeff_[iv * mx + iu];
        dct_x_.inverse(line_in_.data(), nullptr, line_out_.data());
        for (size_t ix = 0; ix < mx; ix++)
            spectral_tmp_[iv * mx + ix] = line_out_[ix];
    }
    for (size_t ix = 0; ix < mx; ix++) {
        for (size_t iv = 0; iv < ny; iv++)
            line_in_[iv] = spectral_tmp_[iv * mx + ix];
        dct_y_.inverse(line_in_.data(), line_out_.data(), nullptr);
        for (size_t iy = 0; iy < ny; iy++)
            sys.field_x[iy * mx + ix] = line_out_[iy];
    }
    for (size_t iv = 0; iv < ny; iv++) {
        for (size_t iu = 0; iu < mx; iu++)
            line_in_[iu] = field_y_coeff_[iv * mx + iu];
        dct_x_.inverse(line_in_.data(), line_out_.data(), nullptr);
        for (size_t ix = 0; ix < mx; ix++)
            spectral_tmp_[iv * mx + ix] = line_out_[ix];
    }
    for (size_t ix = 0; ix < mx; ix++) {
        for (size_t iv = 0; iv < ny; iv++)
            line_in_[iv] = spectral_tmp_[iv * mx + ix];
        dct_y_.inverse(line_in_.data(), nullptr, line_out_.data());
        for (size_t iy = 0; iy < ny; iy++)
            sys.field_y[iy * mx + ix] = line_out_[iy];
    }
}

void EPlaceSolver::compute_routing_demand(const std::vector<double>& x,
                                          const std::vector<double>& y) {
    std::fill(route_demand_h_.begin(), route_demand_h_.end(), 0.0);
    std::fill(route_demand_v_.begin(), route_demand_v_.end(), 0.0);
    int grid_w = static_cast<int>(device_grid_width_);
    int grid_h = static_cast<int>(device_grid_height_);
    for (size_t net = 0; net < net_id_.size(); net++) {
        int begin = net_pin_start_[net];
        int end = net_pin_start_[net + 1];
        if (end - begin < 2)
            continue;
        double amount = net_weights_[net_id_[net]] * net_wire_factor_[net];
        if (amount == 0.0)
            continue;
        double xl = std::numeric_limits<double>::infinity();
        double xh = -xl;
        double yl = xl;
        double yh = xh;
        for (int pin = begin; pin < end; pin++) {
            size_t node = static_cast<size_t>(net_pin_node_[pin]);
            xl = std::min(xl, x[node]);
            xh = std::max(xh, x[node]);
            yl = std::min(yl, y[node]);
            yh = std::max(yh, y[node]);
        }
        double hd = (yh - yl) + route_wire_pitch_;
        double wd = (xh - xl) + route_wire_pitch_;
        add_box_demand(route_demand_h_, grid_w, grid_h, xl, xh, yl - 0.5 * route_wire_pitch_, yh + 0.5 * route_wire_pitch_, amount / hd);
        add_box_demand(route_demand_v_, grid_w, grid_h, xl - 0.5 * route_wire_pitch_, xh + 0.5 * route_wire_pitch_, yl, yh, amount / wd);
    }
}

double EPlaceSolver::get_delay(const t_physical_tile_loc& from,
                               const t_physical_tile_loc& to,
                               bool& valid) const {
    valid = false;
    if (!place_delay_model_)
        return 0.0;
    float delay = place_delay_model_->delay(from, 0, to, 0);
    if (delay >= ROUTER_LOOKAHEAD_NO_PATH_SENTINEL)
        return 0.0;
    valid = true;
    return delay;
}

double EPlaceSolver::get_delay_slope(const t_physical_tile_loc& driver_loc,
                                     const t_physical_tile_loc& sink_loc,
                                     double current_delay,
                                     bool x_dim) const {
    bool current_valid = current_delay < static_cast<double>(ROUTER_LOOKAHEAD_NO_PATH_SENTINEL) && current_delay >= 0.0;
    if (!current_valid || !place_delay_model_)
        return 1.0;

    int delta = x_dim ? sink_loc.x - driver_loc.x : sink_loc.y - driver_loc.y;
    int step = delta >= 0 ? 1 : -1;
    int max_val = x_dim ? static_cast<int>(device_grid_width_) : static_cast<int>(device_grid_height_);
    int sink_pos = x_dim ? sink_loc.x : sink_loc.y;
    auto shifted = [&](int amount) {
        t_physical_tile_loc loc = sink_loc;
        if (x_dim)
            loc.x += amount;
        else
            loc.y += amount;
        return loc;
    };

    bool forward_valid = false;
    bool backward_valid = false;
    double forward_delay = 0.0;
    double backward_delay = 0.0;
    int forward_pos = sink_pos + step;
    int backward_pos = sink_pos - step;
    if (forward_pos >= 0 && forward_pos < max_val)
        forward_delay = get_delay(driver_loc, shifted(step), forward_valid);
    if (backward_pos >= 0 && backward_pos < max_val)
        backward_delay = get_delay(driver_loc, shifted(-step), backward_valid);
    if (!forward_valid && !backward_valid)
        return 1.0;

    double forward_difference = forward_delay - current_delay;
    double backward_difference = current_delay - backward_delay;
    if (!backward_valid)
        return forward_difference;
    if (!forward_valid)
        return backward_difference;
    // At zero separation the central difference of a symmetric delay model is
    // zero, which would ignore the cost of leaving the driver's tile. Use the
    // forward difference there, matching the B2B solver.
    if (delta == 0)
        return forward_difference;
    return 0.5 * (forward_difference + backward_difference);
}

void EPlaceSolver::update_timing_connections(const PartialPlacement& legalized_placement) {
    timing_conns_.clear();
    if (!timing_enabled_ || ap_timing_tradeoff_ <= 0.0f || !pre_cluster_timing_manager_.is_valid())
        return;
    const SetupTimingInfo& timing_info = pre_cluster_timing_manager_.get_timing_info();
    int grid_w = static_cast<int>(device_grid_width_);
    int grid_h = static_cast<int>(device_grid_height_);
    auto tile_of = [&](APBlockId blk_id) {
        int tx = static_cast<int>(std::floor(legalized_placement.block_x_locs[blk_id]));
        int ty = static_cast<int>(std::floor(legalized_placement.block_y_locs[blk_id]));
        tx = std::max(0, std::min(grid_w - 1, tx));
        ty = std::max(0, std::min(grid_h - 1, ty));
        return t_physical_tile_loc(tx, ty, 0);
    };

    for (APNetId net_id : netlist_.nets()) {
        if (netlist_.net_is_ignored(net_id))
            continue;
        APPinId driver_pin = netlist_.net_driver(net_id);
        if (!driver_pin.is_valid())
            continue;
        APBlockId driver_blk = netlist_.pin_block(driver_pin);
        int driver_node = blk_node_[driver_blk];
        if (driver_node < 0)
            continue;
        t_physical_tile_loc driver_loc = tile_of(driver_blk);

        auto neighbor = [&](int dx, int dy) {
            return t_physical_tile_loc(std::max(0, std::min(grid_w - 1, driver_loc.x + dx)),
                                       std::max(0, std::min(grid_h - 1, driver_loc.y + dy)),
                                       0);
        };
        int step_x = driver_loc.x < grid_w - 1 ? 1 : (driver_loc.x > 0 ? -1 : 0);
        int step_y = driver_loc.y < grid_h - 1 ? 1 : (driver_loc.y > 0 ? -1 : 0);
        bool norm_ok_x = false;
        bool norm_ok_y = false;
        double norm_x = 1.0;
        double norm_y = 1.0;
        if (step_x != 0) {
            double hop = get_delay(driver_loc, neighbor(step_x, 0), norm_ok_x);
            if (norm_ok_x && hop > 1e-18)
                norm_x = 1.0 / hop;
        }
        if (step_y != 0) {
            double hop = get_delay(driver_loc, neighbor(0, step_y), norm_ok_y);
            if (norm_ok_y && hop > 1e-18)
                norm_y = 1.0 / hop;
        }

        for (APPinId sink_pin : netlist_.net_sinks(net_id)) {
            APBlockId sink_blk = netlist_.pin_block(sink_pin);
            int sink_node = blk_node_[sink_blk];
            if (sink_node < 0 || sink_node == driver_node)
                continue;
            AtomPinId atom_pin = netlist_.pin_atom_pin(sink_pin);
            if (!atom_pin.is_valid())
                continue;
            double crit = timing_info.setup_pin_criticality(atom_pin);
            crit = clamp_double(crit, 0.0, 1.0);
            double multiplier = (1.0 + crit) * pin_timing_mult_[sink_pin];
            t_physical_tile_loc sink_loc = tile_of(sink_blk);
            bool delay_ok = false;
            double delay = get_delay(driver_loc, sink_loc, delay_ok);
            double slope_x = get_delay_slope(driver_loc, sink_loc, delay_ok ? delay : ROUTER_LOOKAHEAD_NO_PATH_SENTINEL, true);
            double slope_y = get_delay_slope(driver_loc, sink_loc, delay_ok ? delay : ROUTER_LOOKAHEAD_NO_PATH_SENTINEL, false);
            slope_x = std::max(0.0, slope_x);
            slope_y = std::max(0.0, slope_y);
            double base = static_cast<double>(ap_timing_tradeoff_) * net_weights_[net_id] * timing_slope_fac_ * multiplier;
            TimingConnection conn;
            conn.driver_node = driver_node;
            conn.sink_node = sink_node;
            conn.weight_x = base * slope_x * norm_x;
            conn.weight_y = base * slope_y * norm_y;
            if (conn.weight_x > 0.0 || conn.weight_y > 0.0)
                timing_conns_.push_back(conn);
        }
    }
}

void EPlaceSolver::update_net_weights(const PreClusterTimingManager& pre_cluster_timing_manager) {
    double wire_scale = 1.0;
    if (pre_cluster_timing_manager.is_valid() && ap_timing_tradeoff_ > 0.0f) {
        timing_enabled_ = true;
        wire_scale = std::max(0.0, 1.0 - static_cast<double>(ap_timing_tradeoff_));
        const SetupTimingInfo& timing_info = pre_cluster_timing_manager.get_timing_info();
        for (APNetId net_id : netlist_.nets()) {
            if (netlist_.net_is_ignored(net_id))
                continue;
            for (APPinId sink_pin : netlist_.net_sinks(net_id)) {
                AtomPinId atom_pin = netlist_.pin_atom_pin(sink_pin);
                if (!atom_pin.is_valid())
                    continue;
                double crit = clamp_double(timing_info.setup_pin_criticality(atom_pin), 0.0, 1.0);
                double updated = static_cast<double>(pin_timing_mult_[sink_pin]);
                updated *= std::exp(timing_mult_eta_ * (crit - timing_crit_ref_) / (1.0 - timing_crit_ref_));
                pin_timing_mult_[sink_pin] = static_cast<float>(clamp_double(updated, 1.0, timing_mult_max_));
            }
        }
        num_timing_updates_++;
    }
    for (size_t net = 0; net < net_id_.size(); net++)
        net_weight_[net] = wire_scale * net_weights_[net_id_[net]];
    grad_is_stale_ = true;
}

void EPlaceSolver::check_gradients() {
    ObjectiveTerms base = compute_wirelength_terms(x_, y_);
    std::vector<double> saved_x = wl_grad_x_;
    std::vector<double> saved_y = wl_grad_y_;
    double base_value = base.wirelength + base.timing + base.routability;
    constexpr double kEps = 1e-4;
    double worst = 0.0;
    size_t checks = 0;
    for (size_t i = 0; i < num_movable_nodes_ && checks < 4; i += std::max(size_t(1), num_movable_nodes_ / 4)) {
        if (wl_precond_[i] == 0.0)
            continue;
        double original = x_[i];
        x_[i] = original + kEps;
        ObjectiveTerms shifted = compute_wirelength_terms(x_, y_);
        x_[i] = original;
        double numeric = ((shifted.wirelength + shifted.timing + shifted.routability) - base_value) / kEps;
        double analytic = saved_x[i];
        double scale = std::max(1.0, std::max(std::abs(numeric), std::abs(analytic)));
        worst = std::max(worst, std::abs(numeric - analytic) / scale);
        checks++;
    }
    compute_wirelength_terms(x_, y_);
    VTR_LOG("\tePlace wirelength/timing gradient check on %zu nodes, worst relative error %g\n",
            checks,
            worst);
    (void)saved_y;
}

void EPlaceSolver::print_statistics() {
    VTR_LOG("ePlace Solver Statistics:\n");
    VTR_LOG("\tNesterov iterations: %u\n", total_num_iters_);
    VTR_LOG("\tObjective evaluations: %u\n", total_num_evals_);
    VTR_LOG("\tStages: %u\n", num_stages_);
    VTR_LOG("\tFinal overflow: %g\n", avg_overflow_);
    VTR_LOG("\tFinal gamma: %g\n", gamma_);
    for (const DensitySystem& sys : systems_) {
        VTR_LOG("\tDimension %s: overflow %g, lambda %g, energy %g\n",
                sys.name.c_str(),
                sys.overflow,
                sys.lambda,
                sys.phi);
    }
    VTR_LOG("\tTiming updates: %u, timing arcs: %zu\n", num_timing_updates_, timing_conns_.size());
    if (!routing_enabled_) {
        VTR_LOG("\tRoutability penalty: disabled\n");
    } else if (routing_start_iter_ < 0) {
        VTR_LOG("\tRoutability penalty: enabled but never activated\n");
    } else {
        VTR_LOG("\tRoutability penalty: activated at iteration %d, demand overflow %g, max utilization %g\n",
                routing_start_iter_,
                routing_overflow_,
                routing_max_util_);
    }
    if (converged_)
        VTR_LOG("\tStopped: density target reached or iteration limit hit\n");
}
