#pragma once
/**
 * @file
 * @brief   Declaration of the ePlace-style analytical solver used in the AP
 *          flow.
 *
 * This solver follows the nonlinear, electrostatics-based formulation of
 * ePlace / elfPlace:
 *      ePlace:   https://doi.org/10.1145/2699873
 *      elfPlace: https://doi.org/10.1109/TCAD.2021.3053191
 *
 * The placement problem is written as a constrained optimization problem and
 * the constraints are moved into the objective with Lagrangian relaxation:
 *
 *      min  (1 - t) * W_gamma(x, y)                           wirelength
 *           + sum_d lambda_d * (Phi_d + 0.5 * c_d * Phi_d^2)  density
 *           + t * sum_a mu_a * D_a(x, y)                      timing
 *           + w_r * sum_b (nu_b * U_b + 0.5 * rho * C_b * max(0, U_b / C_b - 1)^2)
 *                                                             routability
 *
 * where:
 *  - W_gamma is a smooth approximation of the HPWL. Either the weighted
 *    average (WA) or the log-sum-exp (LSE) model can be used; both are
 *    controlled by the smoothing coefficient gamma (smaller is closer to the
 *    true HPWL, but less smooth).
 *  - Phi_d is the electrostatic potential energy of primitive dimension d
 *    (e.g. LUTs, FFs, memories). Blocks are positive charges whose amount of
 *    charge is their mass in that dimension; minimizing the energy spreads
 *    the blocks to an even density. lambda_d is the density multiplier.
 *  - D_a is a smooth, linearized estimate of the delay of timing arc a (a
 *    connection from a net driver to one of its sinks) and mu_a is the
 *    multiplier of that arc, driven by the arc's setup criticality.
 *  - U_b is the routing demand (RUDY) of routing bin b, C_b is its capacity,
 *    and nu_b is the multiplier of the bin's capacity constraint.
 *
 * The primal problem is solved with Nesterov's accelerated gradient method
 * using a Barzilai-Borwein step size (ePlace Algorithm 2). The multipliers are
 * updated with (sub-)gradient style rules between primal steps.
 *
 * Unlike the linear-system based solvers, this solver spreads the blocks on
 * its own. Each call to solve() runs one stage of the optimization, continuing
 * from where the previous call stopped. The partial legalizer and the timing
 * analysis which the Global Placer runs between calls close the outer loop:
 * the timing analysis provides the criticalities that drive the timing
 * multipliers.
 */

#include <memory>
#include <string>
#include <vector>
#include "analytical_solver.h"
#include "ap_flow_enums.h"
#include "ap_netlist_fwd.h"
#include "eplace_dct.h"
#include "primitive_vector_fwd.h"
#include "vtr_vector.h"

// Forward declarations
class FlatPlacementDensityManager;
struct t_ap_eplace_opts;
struct t_physical_tile_loc;

/**
 * @brief An analytical solver based on ePlace: a smooth wirelength model, an
 *        electrostatic density penalty, and timing and routability penalty
 *        terms, optimized together with Nesterov's method.
 *
 * See the file comment for the formulation.
 */
class EPlaceSolver : public AnalyticalSolver {
  public:
    EPlaceSolver(const APNetlist& ap_netlist,
                 const DeviceGrid& device_grid,
                 const AtomNetlist& atom_netlist,
                 const PreClusterTimingManager& pre_cluster_timing_manager,
                 std::shared_ptr<PlaceDelayModel> place_delay_model,
                 std::shared_ptr<FlatPlacementDensityManager> density_manager,
                 float ap_timing_tradeoff,
                 const t_ap_eplace_opts& eplace_opts,
                 int log_verbosity);

    /**
     * @brief Run one stage of the optimization.
     *
     * In the first iteration, this initializes the placement and runs until
     * the blocks are roughly spread. In later iterations, this continues from
     * the solver's own previous solution (not from the legalized placement
     * passed in) for a fixed number of steps. The legalized placement passed
     * in is only used to linearize the delay of the timing arcs.
     */
    void solve(unsigned iteration, PartialPlacement& p_placement) final;

    void print_statistics() final;

    /**
     * @brief Update the timing multipliers using the criticalities from the
     *        most recent timing analysis.
     */
    void update_net_weights(const PreClusterTimingManager& pre_cluster_timing_manager) final;

    /**
     * @brief Returns true once the density overflow target has been reached
     *        (or the iteration limit was hit). No further progress will be
     *        made by calling solve after this.
     */
    bool is_converged() const final { return converged_; }

    /// Density, timing, and routability are penalty terms, so this solver
    /// spreads blocks itself and does not use a partial legalizer.
    bool spreads_itself() const final { return true; }

  private:
    // ========================================================================
    // Algorithm constants
    // ========================================================================
    // The density multiplier constants follow elfPlace (Section IV of the
    // paper), with the values used by its open-source implementation.

    /// @brief Initial ratio between the norm of the density gradient and the
    ///        norm of the wirelength gradient.
    static constexpr double lambda_eta_ = 8e-5;
    /// @brief Weight of the quadratic term of the augmented density penalty,
    ///        relative to the initial energy.
    static constexpr double lambda_beta_ = 1e3;
    /// @brief Range of the growth rate of the density multiplier step size.
    static constexpr double lambda_alpha_low_ = 1.05;
    static constexpr double lambda_alpha_high_ = 1.06;

    /// @brief The density overflow at which the solver is considered to have
    ///        converged.
    static constexpr double stop_overflow_ = 0.10;
    /// @brief The density overflow at which the first stage ends, handing the
    ///        placement to the legalizer and the timing analyzer for the first
    ///        time.
    static constexpr double first_stage_overflow_ = 0.30;
    /// @brief The number of Nesterov steps in each stage after the first.
    static constexpr unsigned stage_num_iters_ = 30;
    /// @brief The minimum / maximum number of Nesterov steps in total.
    static constexpr unsigned min_num_iters_ = 20;
    static constexpr unsigned max_num_iters_ = 2000;
    /// @brief Stop if the overflow has not improved for this many steps.
    static constexpr unsigned max_stalled_iters_ = 200;
    /// @brief The maximum number of step size backtracks per Nesterov step.
    static constexpr unsigned max_backtracks_ = 10;

    /// @brief Step of the multiplicative timing multiplier update.
    static constexpr double timing_mult_eta_ = 0.3;
    /// @brief Arcs with a criticality above this are treated as violating.
    static constexpr double timing_crit_ref_ = 0.8;
    /// @brief Upper bound on the accumulated timing multiplier.
    static constexpr double timing_mult_max_ = 8.0;
    /// @brief Same scaling factor the B2B solver applies to its timing term.
    static constexpr double timing_slope_fac_ = 0.75;

    /// @brief The density overflow below which the routability term turns on.
    ///        Before this, the bounding boxes say little about the routing.
    static constexpr double route_start_overflow_ = 0.30;
    /// @brief The fraction of the channel width treated as capacity.
    static constexpr double route_target_util_ = 0.8;
    /// @brief Step of the routing multiplier update (per Nesterov step).
    static constexpr double route_mult_step_ = 0.02;
    /// @brief Weight of the quadratic term of the augmented routing penalty.
    static constexpr double route_rho_ = 1.0;
    /// @brief Upper bound on a routing multiplier.
    static constexpr double route_mult_max_ = 4.0;
    /// @brief The width (in tiles) over which a wire is assumed to be spread
    ///        perpendicular to its direction. This is the pitch of a channel.
    static constexpr double route_wire_pitch_ = 1.0;

    // ========================================================================
    // Data structures
    // ========================================================================

    /// @brief A connection from the driver of a net to one of its sinks, with
    ///        the weight of its delay in each dimension.
    struct TimingConnection {
        int driver_node;
        int sink_node;
        double weight_x;
        double weight_y;
    };

    /**
     * @brief An electrostatic system for one primitive dimension.
     *
     * Each dimension of the primitive vector (LUT, FF, ...) has its own
     * capacity on each tile, so each has its own density map, its own fillers,
     * and its own multiplier (as in elfPlace).
     */
    struct DensitySystem {
        /// @brief The primitive dimension this system spreads.
        PrimitiveVectorDim dim;
        /// @brief Name of the dimension, for logging.
        std::string name;

        /// @brief The largest capacity per unit of tile area of any tile. A
        ///        tile with this capacity is treated as completely free; other
        ///        tiles are partially blocked by fixed charge.
        double max_capacity_density = 0.0;
        /// @brief Factor applied to the capacities so that the movable mass
        ///        fits (only larger than one on over-subscribed devices).
        double capacity_scale = 1.0;
        /// @brief The total mass of the movable blocks in this dimension.
        double total_movable_mass = 0.0;

        /// @brief The instances (movable blocks, followed by fillers) with mass
        ///        in this dimension.
        std::vector<int> inst_node;
        /// @brief The number of instances which are movable blocks.
        size_t num_block_insts = 0;
        /// @brief The mass of each instance.
        std::vector<double> inst_mass;
        /// @brief The area of each instance (its mass over the max capacity
        ///        density), in tiles.
        std::vector<double> inst_area;
        /// @brief Half of the stretched width / height of each instance.
        std::vector<double> inst_half_w;
        std::vector<double> inst_half_h;
        /// @brief The charge per unit of stretched area of each instance.
        std::vector<double> inst_charge_density;

        /// @brief The charge in each bin due to missing capacity and fixed blocks.
        std::vector<double> fixed_map;
        /// @brief Scratch: the density map and the field maps.
        std::vector<double> density_map;
        std::vector<double> field_x;
        std::vector<double> field_y;

        /// @brief The (target) capacity of each bin of the density manager.
        ///        Used to measure the overflow the legalizer will see.
        std::vector<double> bin_capacity;
        /// @brief Scratch: the mass in each bin of the density manager.
        std::vector<double> bin_utilization;

        /// @brief The density multiplier.
        double lambda = 0.0;
        /// @brief The energy at the last evaluated placement.
        double phi = 0.0;
        /// @brief The energy of the initial placement.
        double phi_0 = 0.0;
        /// @brief The coefficient of the quadratic term of the penalty.
        double cs = 0.0;
        /// @brief The overflow of this dimension at the current placement.
        double overflow = 1.0;
        /// @brief Preconditioner terms (see precondition).
        double precond_ratio = 1.0;
        double wl_precond_mean = 1.0;
        /// @brief Weight of this dimension when averaging over dimensions.
        double weight = 0.0;
    };

    /// @brief The value of each term of the objective (without the density).
    struct ObjectiveTerms {
        double wirelength = 0.0;
        double timing = 0.0;
        double routability = 0.0;
    };

    // ========================================================================
    // Construction
    // ========================================================================
    void build_nodes();
    void build_nets();
    void build_grid();
    void build_density_systems();
    void build_routing_capacity();

    // ========================================================================
    // Stages
    // ========================================================================
    void initialize_placement(const PartialPlacement& p_placement);
    void initialize_lambdas();
    void initialize_nesterov();
    void run_stage(unsigned stage);
    void nesterov_step();
    void update_lambdas();
    void update_gamma();
    void update_overflow();
    void update_routing_multipliers();
    void update_wl_precond();
    void update_timing_connections(const PartialPlacement& legalized_placement);
    void store_solution(PartialPlacement& p_placement) const;
    void clamp_to_device(std::vector<double>& x, std::vector<double>& y) const;

    // ========================================================================
    // Objective and gradient
    // ========================================================================
    /**
     * @brief Compute the preconditioned gradient of the whole objective at
     *        the given placement.
     */
    void evaluate(const std::vector<double>& x,
                  const std::vector<double>& y,
                  std::vector<double>& grad_x,
                  std::vector<double>& grad_y);

    /**
     * @brief Compute the wirelength, timing, and routability terms and their
     *        gradient (stored in wl_grad_x_ / wl_grad_y_).
     */
    ObjectiveTerms compute_wirelength_terms(const std::vector<double>& x,
                                            const std::vector<double>& y);

    /**
     * @brief Compute the density term and its gradient (stored in
     *        density_grad_x_ / density_grad_y_).
     *
     *  @param use_lambdas  If false, the multipliers are treated as one. This
     *                      is used to initialize the multipliers.
     */
    void compute_density_terms(const std::vector<double>& x,
                               const std::vector<double>& y,
                               bool use_lambdas);

    void compute_electrostatics(DensitySystem& sys,
                                const std::vector<double>& x,
                                const std::vector<double>& y);

    void compute_routing_demand(const std::vector<double>& x,
                                const std::vector<double>& y);

    double get_delay(const t_physical_tile_loc& from, const t_physical_tile_loc& to, bool& valid) const;
    double get_delay_slope(const t_physical_tile_loc& driver_loc,
                           const t_physical_tile_loc& sink_loc,
                           double current_delay,
                           bool x_dim) const;

    /// @brief Debug method which compares the analytic gradients against
    ///        finite differences.
    void check_gradients();

    // ========================================================================
    // Problem description
    // ========================================================================
    const PreClusterTimingManager& pre_cluster_timing_manager_;
    std::shared_ptr<PlaceDelayModel> place_delay_model_;
    std::shared_ptr<FlatPlacementDensityManager> density_manager_;

    /// @brief The wirelength model and its base smoothing coefficient (in bins).
    e_ap_eplace_wl_model wl_model_;
    double base_gamma_coeff_;
    /// @brief The weight of the routability term. Zero turns it off.
    double routability_weight_;

    /// @brief The size of the device, in tiles.
    double die_w_;
    double die_h_;

    // The nodes are every object with a position. They are ordered as:
    //      [movable blocks | fillers | fixed blocks]
    // The first two groups are the variables of the optimization problem.
    size_t num_movable_nodes_ = 0;
    size_t num_filler_nodes_ = 0;
    size_t num_var_nodes_ = 0;
    size_t num_fixed_nodes_ = 0;
    size_t num_nodes_ = 0;
    /// @brief The node of each AP block.
    vtr::vector<APBlockId, int> blk_node_;
    /// @brief The AP block of each movable node.
    std::vector<APBlockId> movable_node_blk_;
    /// @brief The AP block of each fixed node.
    std::vector<APBlockId> fixed_node_blk_;

    // The nets, stored in compressed form. Each net contains each node once.
    std::vector<int> net_pin_start_;
    std::vector<int> net_pin_node_;
    std::vector<APNetId> net_id_;
    /// @brief The weight of each net in the wirelength term.
    std::vector<double> net_weight_;
    /// @brief The amount of wire each net is expected to use relative to its
    ///        HPWL (from the RISA wiring distribution).
    std::vector<double> net_wire_factor_;
    size_t max_net_degree_ = 0;

    // Timing.
    bool timing_enabled_ = false;
    std::vector<TimingConnection> timing_conns_;
    /// @brief The accumulated multiplier of the arc ending at each pin.
    vtr::vector<APPinId, float> pin_timing_mult_;

    // Density.
    std::vector<DensitySystem> systems_;
    size_t num_bins_x_ = 0;
    size_t num_bins_y_ = 0;
    double bin_w_ = 1.0;
    double bin_h_ = 1.0;
    EPlaceDct1D dct_x_;
    EPlaceDct1D dct_y_;
    /// @brief Per-frequency factors which turn the cosine transform of the
    ///        density into the coefficients of the field and of the energy.
    std::vector<double> field_x_coeff_;
    std::vector<double> field_y_coeff_;
    /// @brief The bin of the density manager which contains each tile.
    std::vector<int> tile_bin_;
    size_t num_density_manager_bins_ = 0;

    // Routability. The routing bins are the tiles of the device.
    bool routing_enabled_ = false;
    bool routing_active_ = false;
    std::vector<double> route_cap_h_;
    std::vector<double> route_cap_v_;
    std::vector<double> route_demand_h_;
    std::vector<double> route_demand_v_;
    std::vector<double> route_mult_h_;
    std::vector<double> route_mult_v_;
    std::vector<double> route_price_h_;
    std::vector<double> route_price_v_;

    // ========================================================================
    // Optimizer state
    // ========================================================================
    /// @brief The reference solution of Nesterov's method (v_k). The gradient
    ///        is always evaluated here, and this is the reported solution.
    std::vector<double> x_;
    std::vector<double> y_;
    /// @brief The major solution of Nesterov's method (u_k).
    std::vector<double> major_x_;
    std::vector<double> major_y_;
    /// @brief The preconditioned gradient at the reference solution.
    std::vector<double> grad_x_;
    std::vector<double> grad_y_;
    /// @brief The acceleration parameter and the step size.
    double nesterov_a_ = 1.0;
    double step_size_ = 0.0;
    bool nesterov_initialized_ = false;
    /// @brief Set when the objective changed discontinuously, which makes the
    ///        stored gradient out of date.
    bool grad_is_stale_ = false;

    /// @brief The current smoothing coefficient of the wirelength model.
    double gamma_ = 1.0;
    /// @brief The step size of the density multiplier update.
    double lambda_step_ = 0.0;
    /// @brief The wirelength part of the preconditioner of each variable.
    std::vector<double> wl_precond_;
    /// @brief The overflow averaged over the dimensions.
    double avg_overflow_ = 1.0;
    double best_overflow_ = 1.0;
    unsigned num_stalled_iters_ = 0;

    /// @brief The terms of the objective at the last evaluated placement.
    ObjectiveTerms last_terms_;

    // Scratch space.
    std::vector<double> cand_x_;
    std::vector<double> cand_y_;
    std::vector<double> cand_major_x_;
    std::vector<double> cand_major_y_;
    std::vector<double> cand_grad_x_;
    std::vector<double> cand_grad_y_;
    std::vector<double> wl_grad_x_;
    std::vector<double> wl_grad_y_;
    std::vector<double> density_grad_x_;
    std::vector<double> density_grad_y_;
    std::vector<double> precond_;
    std::vector<double> spectral_;
    std::vector<double> spectral_tmp_;
    std::vector<double> line_in_;
    std::vector<double> line_out_;
    std::vector<double> ov_x_dens_;
    std::vector<double> ov_x_force_;
    std::vector<double> ov_y_dens_;
    std::vector<double> ov_y_force_;
    std::vector<double> exp_pos_x_;
    std::vector<double> exp_neg_x_;
    std::vector<double> exp_pos_y_;
    std::vector<double> exp_neg_y_;

    // ========================================================================
    // Bookkeeping
    // ========================================================================
    bool converged_ = false;
    unsigned total_num_iters_ = 0;
    unsigned total_num_evals_ = 0;
    unsigned num_stages_ = 0;
    unsigned num_timing_updates_ = 0;
    int routing_start_iter_ = -1;
    double routing_overflow_at_start_ = 0.0;
    double routing_overflow_ = 0.0;
    double routing_max_util_ = 0.0;
};
