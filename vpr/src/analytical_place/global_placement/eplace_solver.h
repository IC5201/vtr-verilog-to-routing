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
 *      min  (1 - t) * W_gamma(x, y)                           Wirelength
 *           + sum_d lambda_d * (Phi_d + 0.5 * c_d * Phi_d^2)  density
 *           + t * sum_a mu_a * D_a(x, y)                      Timing
 *           + w_r * sum_b (nu_b * U_b + 0.5 * rho * C_b * max(0, U_b / C_b - 1)^2)
 *                                                             Routability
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
 *  - D_a is a smooth, linearized estimate of the delay of Timing arc a (a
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
 * from where the previous call stopped. The partial legalizer and the Timing
 * analysis which the Global Placer runs between calls close the outer loop:
 * the Timing analysis provides the criticalities that drive the Timing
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
 * @brief An analytical solver based on ePlace: a smooth Wirelength model, an
 *        electrostatic density penalty, and Timing and Routability penalty
 *        terms, optimized together with Nesterov's method.
 *
 * See the file comment for the formulation.
 */
class EPlaceSolver : public AnalyticalSolver {
  public:
    EPlaceSolver(const APNetlist& ApNetlist,
                 const DeviceGrid& DeviceGrid,
                 const AtomNetlist& AtomNetlist,
                 const PreClusterTimingManager& PreClusterTimingManager,
                 std::shared_ptr<PlaceDelayModel> PlaceDelayModel,
                 std::shared_ptr<FlatPlacementDensityManager> DensityManager,
                 float ApTimingTradeoff,
                 const t_ap_eplace_opts& EplaceOpts,
                 int LogVerbosity);

    /**
     * @brief Run one stage of the optimization.
     *
     * In the first iteration, this initializes the placement and runs until
     * the blocks are roughly spread. In later iterations, this continues from
     * the solver's own previous solution (not from the legalized placement
     * passed in) for a fixed number of steps. The legalized placement passed
     * in is only used to linearize the delay of the Timing arcs.
     */
    void solve(unsigned iteration, PartialPlacement& PPlacement) final;

    void print_statistics() final;

    /**
     * @brief Update the Timing multipliers using the criticalities from the
     *        most recent Timing analysis.
     */
    void update_net_weights(const PreClusterTimingManager& PreClusterTimingManager) final;

    /**
     * @brief Returns true once the density Overflow target has been reached
     *        (or the iteration limit was hit). No further progress will be
     *        made by calling solve after this.
     */
    bool is_converged() const final { return Converged_; }

    /// Density, Timing, and Routability are penalty terms, so this solver
    /// spreads blocks itself and does not use a partial legalizer.
    bool spreads_itself() const final { return true; }

  private:
    // ========================================================================
    // Algorithm constants
    // ========================================================================
    // The density multiplier constants follow elfPlace (Section IV of the
    // paper), with the values used by its open-source implementation.

    /// @brief Initial ratio between the norm of the density gradient and the
    ///        norm of the Wirelength gradient.
    static constexpr double LambdaEta_ = 8e-5;
    /// @brief Weight of the quadratic term of the augmented density penalty,
    ///        relative to the initial energy.
    static constexpr double LambdaBeta_ = 1e3;
    /// @brief Range of the growth rate of the density multiplier step size.
    static constexpr double LambdaAlphaLow_ = 1.05;
    static constexpr double LambdaAlphaHigh_ = 1.06;

    /// @brief The density Overflow at which the solver is considered to have
    ///        converged.
    static constexpr double StopOverflow_ = 0.10;
    /// @brief The density Overflow at which the first stage ends, handing the
    ///        placement to the legalizer and the Timing analyzer for the first
    ///        time.
    static constexpr double FirstStageOverflow_ = 0.30;
    /// @brief The number of Nesterov steps in each stage after the first.
    static constexpr unsigned StageNumIters_ = 30;
    /// @brief The minimum / maximum number of Nesterov steps in total.
    static constexpr unsigned MinNumIters_ = 20;
    static constexpr unsigned MaxNumIters_ = 2000;
    /// @brief Stop if the Overflow has not improved for this many steps.
    static constexpr unsigned MaxStalledIters_ = 200;
    /// @brief The maximum number of step size backtracks per Nesterov step.
    static constexpr unsigned MaxBacktracks_ = 10;

    /// @brief Step of the multiplicative Timing multiplier update.
    static constexpr double TimingMultEta_ = 0.3;
    /// @brief Arcs with a criticality above this are treated as violating.
    static constexpr double TimingCritRef_ = 0.8;
    /// @brief Upper bound on the accumulated Timing multiplier.
    static constexpr double TimingMultMax_ = 8.0;
    /// @brief Same scaling factor the B2B solver applies to its Timing term.
    static constexpr double TimingSlopeFac_ = 0.75;

    /// @brief The density Overflow below which the Routability term turns on.
    ///        Before this, the bounding boxes say little about the routing.
    static constexpr double RouteStartOverflow_ = 0.30;
    /// @brief The fraction of the channel width treated as capacity.
    static constexpr double RouteTargetUtil_ = 0.8;
    /// @brief Step of the routing multiplier update (per Nesterov step).
    static constexpr double RouteMultStep_ = 0.02;
    /// @brief Weight of the quadratic term of the augmented routing penalty.
    static constexpr double RouteRho_ = 1.0;
    /// @brief Upper bound on a routing multiplier.
    static constexpr double RouteMultMax_ = 4.0;
    /// @brief The width (in tiles) over which a wire is assumed to be spread
    ///        perpendicular to its direction. This is the pitch of a channel.
    static constexpr double RouteWirePitch_ = 1.0;

    // ========================================================================
    // Data structures
    // ========================================================================

    /// @brief A connection from the driver of a net to one of its sinks, with
    ///        the Weight of its delay in each dimension.
    struct TimingConnection {
        int DriverNode;
        int SinkNode;
        double WeightX;
        double WeightY;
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
        PrimitiveVectorDim Dim;
        /// @brief Name of the dimension, for logging.
        std::string Name;

        /// @brief The largest capacity per unit of tile area of any tile. A
        ///        tile with this capacity is treated as completely free; other
        ///        tiles are partially blocked by fixed charge.
        double MaxCapacityDensity = 0.0;
        /// @brief Factor applied to the capacities so that the movable mass
        ///        fits (only larger than one on over-subscribed devices).
        double CapacityScale = 1.0;
        /// @brief The total mass of the movable blocks in this dimension.
        double TotalMovableMass = 0.0;

        /// @brief The instances (movable blocks, followed by fillers) with mass
        ///        in this dimension.
        std::vector<int> InstNode;
        /// @brief The number of instances which are movable blocks.
        size_t NumBlockInsts = 0;
        /// @brief The mass of each instance.
        std::vector<double> InstMass;
        /// @brief The area of each instance (its mass over the max capacity
        ///        density), in tiles.
        std::vector<double> InstArea;
        /// @brief Half of the stretched width / height of each instance.
        std::vector<double> InstHalfW;
        std::vector<double> InstHalfH;
        /// @brief The charge per unit of stretched area of each instance.
        std::vector<double> InstChargeDensity;

        /// @brief The charge in each bin due to missing capacity and fixed blocks.
        std::vector<double> FixedMap;
        /// @brief Scratch: the density map and the field maps.
        std::vector<double> DensityMap;
        std::vector<double> FieldX;
        std::vector<double> FieldY;

        /// @brief The (target) capacity of each bin of the density manager.
        ///        Used to measure the Overflow the legalizer will see.
        std::vector<double> BinCapacity;
        /// @brief Scratch: the mass in each bin of the density manager.
        std::vector<double> BinUtilization;

        /// @brief The density multiplier.
        double Lambda = 0.0;
        /// @brief The energy at the last evaluated placement.
        double Phi = 0.0;
        /// @brief The energy of the initial placement.
        double Phi0 = 0.0;
        /// @brief The coefficient of the quadratic term of the penalty.
        double Cs = 0.0;
        /// @brief The Overflow of this dimension at the current placement.
        double Overflow = 1.0;
        /// @brief Preconditioner terms (see precondition).
        double PrecondRatio = 1.0;
        double WlPrecondMean = 1.0;
        /// @brief Weight of this dimension when averaging over dimensions.
        double Weight = 0.0;
    };

    /// @brief The value of each term of the objective (without the density).
    struct ObjectiveTerms {
        double Wirelength = 0.0;
        double Timing = 0.0;
        double Routability = 0.0;
    };

    // ========================================================================
    // Construction
    // ========================================================================
    void BuildNodes();
    void BuildNets();
    void BuildGrid();
    void BuildDensitySystems();
    void BuildRoutingCapacity();

    // ========================================================================
    // Stages
    // ========================================================================
    void InitializePlacement(const PartialPlacement& PPlacement);
    void InitializeLambdas();
    void InitializeNesterov();
    void RunStage(unsigned stage);
    void NesterovStep();
    void UpdateLambdas();
    void UpdateGamma();
    void UpdateOverflow();
    void UpdateRoutingMultipliers();
    void UpdateWlPrecond();
    void UpdateTimingConnections(const PartialPlacement& LegalizedPlacement);
    void StoreSolution(PartialPlacement& PPlacement) const;
    void ClampToDevice(std::vector<double>& x, std::vector<double>& y) const;

    // ========================================================================
    // Objective and gradient
    // ========================================================================
    /**
     * @brief Compute the preconditioned gradient of the whole objective at
     *        the given placement.
     */
    void Evaluate(const std::vector<double>& x,
                  const std::vector<double>& y,
                  std::vector<double>& GradX,
                  std::vector<double>& GradY);

    /**
     * @brief Compute the Wirelength, Timing, and Routability terms and their
     *        gradient (stored in WlGradX_ / WlGradY_).
     */
    ObjectiveTerms ComputeWirelengthTerms(const std::vector<double>& x,
                                            const std::vector<double>& y);

    /**
     * @brief Compute the density term and its gradient (stored in
     *        DensityGradX_ / DensityGradY_).
     *
     *  @param UseLambdas  If false, the multipliers are treated as one. This
     *                      is used to initialize the multipliers.
     */
    void ComputeDensityTerms(const std::vector<double>& x,
                               const std::vector<double>& y,
                               bool UseLambdas);

    void ComputeElectrostatics(DensitySystem& sys,
                                const std::vector<double>& x,
                                const std::vector<double>& y);

    void ComputeRoutingDemand(const std::vector<double>& x,
                                const std::vector<double>& y);

    double GetDelay(const t_physical_tile_loc& from, const t_physical_tile_loc& to, bool& valid) const;
    double GetDelaySlope(const t_physical_tile_loc& DriverLoc,
                           const t_physical_tile_loc& SinkLoc,
                           double CurrentDelay,
                           bool XDim) const;

    /// @brief Debug method which compares the analytic gradients against
    ///        finite differences.
    void CheckGradients();

    // ========================================================================
    // Problem description
    // ========================================================================
    const PreClusterTimingManager& PreClusterTimingManager_;
    std::shared_ptr<PlaceDelayModel> PlaceDelayModel_;
    std::shared_ptr<FlatPlacementDensityManager> DensityManager_;

    /// @brief The Wirelength model and its base smoothing coefficient (in bins).
    e_ap_eplace_wl_model WlModel_;
    double BaseGammaCoeff_;
    /// @brief The Weight of the Routability term. Zero turns it off.
    double RoutabilityWeight_;

    /// @brief The size of the device, in tiles.
    double DieW_;
    double DieH_;

    // The nodes are every object with a position. They are ordered as:
    //      [movable blocks | fillers | fixed blocks]
    // The first two groups are the variables of the optimization problem.
    size_t NumMovableNodes_ = 0;
    size_t NumFillerNodes_ = 0;
    size_t NumVarNodes_ = 0;
    size_t NumFixedNodes_ = 0;
    size_t NumNodes_ = 0;
    /// @brief The node of each AP block.
    vtr::vector<APBlockId, int> BlkNode_;
    /// @brief The AP block of each movable node.
    std::vector<APBlockId> MovableNodeBlk_;
    /// @brief The AP block of each fixed node.
    std::vector<APBlockId> FixedNodeBlk_;

    // The nets, stored in compressed form. Each net contains each node once.
    std::vector<int> NetPinStart_;
    std::vector<int> NetPinNode_;
    std::vector<APNetId> NetId_;
    /// @brief The Weight of each net in the Wirelength term.
    std::vector<double> NetWeight_;
    /// @brief The amount of wire each net is expected to use relative to its
    ///        HPWL (from the RISA wiring distribution).
    std::vector<double> NetWireFactor_;
    size_t MaxNetDegree_ = 0;

    // Timing.
    bool TimingEnabled_ = false;
    std::vector<TimingConnection> TimingConns_;
    /// @brief The accumulated multiplier of the arc ending at each pin.
    vtr::vector<APPinId, float> PinTimingMult_;

    // Density.
    std::vector<DensitySystem> Systems_;
    size_t NumBinsX_ = 0;
    size_t NumBinsY_ = 0;
    double BinW_ = 1.0;
    double BinH_ = 1.0;
    EPlaceDct1D DctX_;
    EPlaceDct1D DctY_;
    /// @brief Per-frequency factors which turn the cosine transform of the
    ///        density into the coefficients of the field and of the energy.
    std::vector<double> FieldXCoeff_;
    std::vector<double> FieldYCoeff_;
    /// @brief The bin of the density manager which contains each tile.
    std::vector<int> TileBin_;
    size_t NumDensityManagerBins_ = 0;

    // Routability. The routing bins are the tiles of the device.
    bool RoutingEnabled_ = false;
    bool RoutingActive_ = false;
    std::vector<double> RouteCapH_;
    std::vector<double> RouteCapV_;
    std::vector<double> RouteDemandH_;
    std::vector<double> RouteDemandV_;
    std::vector<double> RouteMultH_;
    std::vector<double> RouteMultV_;
    std::vector<double> RoutePriceH_;
    std::vector<double> RoutePriceV_;

    // ========================================================================
    // Optimizer state
    // ========================================================================
    /// @brief The reference solution of Nesterov's method (v_k). The gradient
    ///        is always evaluated here, and this is the reported solution.
    std::vector<double> X_;
    std::vector<double> Y_;
    /// @brief The major solution of Nesterov's method (u_k).
    std::vector<double> MajorX_;
    std::vector<double> MajorY_;
    /// @brief The preconditioned gradient at the reference solution.
    std::vector<double> GradX_;
    std::vector<double> GradY_;
    /// @brief The acceleration parameter and the step size.
    double NesterovA_ = 1.0;
    double StepSize_ = 0.0;
    bool NesterovInitialized_ = false;
    /// @brief Set when the objective changed discontinuously, which makes the
    ///        stored gradient out of date.
    bool GradIsStale_ = false;

    /// @brief The current smoothing coefficient of the Wirelength model.
    double Gamma_ = 1.0;
    /// @brief The step size of the density multiplier update.
    double LambdaStep_ = 0.0;
    /// @brief The Wirelength part of the preconditioner of each variable.
    std::vector<double> WlPrecond_;
    /// @brief The Overflow averaged over the dimensions.
    double AvgOverflow_ = 1.0;
    double BestOverflow_ = 1.0;
    unsigned NumStalledIters_ = 0;

    /// @brief The terms of the objective at the last evaluated placement.
    ObjectiveTerms LastTerms_;

    // Scratch space.
    std::vector<double> CandX_;
    std::vector<double> CandY_;
    std::vector<double> CandMajorX_;
    std::vector<double> CandMajorY_;
    std::vector<double> CandGradX_;
    std::vector<double> CandGradY_;
    std::vector<double> WlGradX_;
    std::vector<double> WlGradY_;
    std::vector<double> DensityGradX_;
    std::vector<double> DensityGradY_;
    std::vector<double> Precond_;
    std::vector<double> Spectral_;
    std::vector<double> SpectralTmp_;
    std::vector<double> LineIn_;
    std::vector<double> LineOut_;
    std::vector<double> OvXDens_;
    std::vector<double> OvXForce_;
    std::vector<double> OvYDens_;
    std::vector<double> OvYForce_;
    std::vector<double> ExpPosX_;
    std::vector<double> ExpNegX_;
    std::vector<double> ExpPosY_;
    std::vector<double> ExpNegY_;

    // ========================================================================
    // Bookkeeping
    // ========================================================================
    bool Converged_ = false;
    unsigned TotalNumIters_ = 0;
    unsigned TotalNumEvals_ = 0;
    unsigned NumStages_ = 0;
    unsigned NumTimingUpdates_ = 0;
    int RoutingStartIter_ = -1;
    double RoutingOverflowAtStart_ = 0.0;
    double RoutingOverflow_ = 0.0;
    double RoutingMaxUtil_ = 0.0;
};
