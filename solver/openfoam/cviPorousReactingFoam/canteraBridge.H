#ifndef CVI_CANTERA_BRIDGE_H
#define CVI_CANTERA_BRIDGE_H

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#ifdef CVI_HAS_CANTERA
#include <cantera/base/Solution.h>
#include <cantera/kinetics/Kinetics.h>
#include <cantera/thermo/ThermoPhase.h>
#endif

namespace cvi
{

struct SpeciesRates
{
    // Net volumetric molar production rates [mol / (m^3 * s)] for:
    // [0]=precursor (CH4/C3H8), [1]=C2H4, [2]=C2H2, [3]=C6H6/PAH, [4]=H2
    std::array<double, 5> omega{0.0, 0.0, 0.0, 0.0, 0.0};
    double reactionEnthalpyWPerM3 = 0.0;
};

class CanteraBridge
{
public:
    CanteraBridge(const std::string& yamlPath, const std::string& precursorName)
    : precursorName_(precursorName)
    {
#ifdef CVI_HAS_CANTERA
        if (!yamlPath.empty())
        {
            sol_ = Cantera::newSolution(yamlPath);
            gas_ = sol_->thermo();
            kin_ = sol_->kinetics();
            const std::array<std::string, 5> names{precursorName, "C2H4", "C2H2", "C6H6", "H2"};
            for (std::size_t i = 0; i < 5; ++i)
            {
                idx_[i] = gas_->speciesIndex(names[i]);
            }
            active_ = true;
        }
#else
        (void)yamlPath;
#endif
    }

    bool active() const { return active_; }

    SpeciesRates evaluate(
        double tempK,
        double pressurePa,
        const std::array<double, 5>& concMolPerM3
    ) const
    {
        SpeciesRates out;
        const double T = std::max(300.0, std::min(2500.0, tempK));
        const double P = std::max(100.0, pressurePa);

#ifdef CVI_HAS_CANTERA
        if (active_ && gas_ && kin_)
        {
            const double cTot = std::max(1e-9, P / (8.314462618 * T));
            std::vector<double> X(gas_->nSpecies(), 0.0);
            double sumX = 0.0;
            for (std::size_t i = 0; i < 5; ++i)
            {
                if (idx_[i] != Cantera::npos)
                {
                    X[idx_[i]] = std::max(0.0, concMolPerM3[i] / cTot);
                    sumX += X[idx_[i]];
                }
            }
            const std::size_t carrierIdx = gas_->speciesIndex("N2") != Cantera::npos
                ? gas_->speciesIndex("N2")
                : gas_->speciesIndex("AR");
            if (carrierIdx != Cantera::npos && sumX < 1.0)
            {
                X[carrierIdx] = 1.0 - sumX;
            }
            gas_->setState_TPX(T, P, X.data());
            std::vector<double> wdot(gas_->nSpecies(), 0.0);
            std::vector<double> hMolar(gas_->nSpecies(), 0.0);
            kin_->getNetProductionRates(wdot.data());     // kmol/(m^3*s)
            gas_->getPartialMolarEnthalpies(hMolar.data()); // J/kmol
            double qRxn = 0.0;
            for (std::size_t k = 0; k < gas_->nSpecies(); ++k)
            {
                qRxn -= wdot[k] * hMolar[k]; // W/m^3
            }
            out.reactionEnthalpyWPerM3 = qRxn;
            for (std::size_t i = 0; i < 5; ++i)
            {
                if (idx_[i] != Cantera::npos)
                {
                    out.omega[i] = wdot[idx_[i]] * 1000.0; // mol/(m^3*s)
                }
            }
            return out;
        }
#endif
        // Built-in Li 2008 / Norinaga reduced gas-phase cascade fallback
        const double R = 8.314462618;
        const double pRatio = std::pow(P / 30000.0, 0.32);
        const double k1 = 1.2e11 * std::exp(-295000.0 / (R * T)) * std::pow(P / 20000.0, 0.65);
        const double k2 = 4.5e9 * std::exp(-242000.0 / (R * T)) * pRatio;
        const double k3 = 1.8e8 * std::exp(-210000.0 / (R * T)) * pRatio;

        const double r1 = k1 * std::max(0.0, concMolPerM3[0]);
        const double r2 = k2 * std::max(0.0, concMolPerM3[1]);
        const double r3 = k3 * std::max(0.0, concMolPerM3[2]);

        out.omega[0] = -r1;
        out.omega[1] = 0.5 * r1 - r2;
        out.omega[2] = 0.70 * r2 - r3;
        out.omega[3] = (1.0 / 3.0) * r3;
        out.omega[4] = r1 + r2 + 0.5 * r3;
        // Endothermic methane cracking ~ 75 kJ/mol CH4
        out.reactionEnthalpyWPerM3 = -75000.0 * r1;
        return out;
    }

private:
    std::string precursorName_;
    bool active_ = false;
#ifdef CVI_HAS_CANTERA
    std::shared_ptr<Cantera::Solution> sol_;
    std::shared_ptr<Cantera::ThermoPhase> gas_;
    std::shared_ptr<Cantera::Kinetics> kin_;
    std::array<std::size_t, 5> idx_{0, 0, 0, 0, 0};
#endif
};

} // namespace cvi

#endif
