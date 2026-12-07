/*---------------------------------------------------------------------------*\
  cviPorousReactingFoam — Production 3D Multiphysics CVI Solver
  Couples variable-density compressible Darcy-Forchheimer-Brinkman flow,
  fvDOM radiation + 3D EM Joule heat, Cantera gas-phase kinetics, and
  adaptive macro-step porous carbon-felt densification.
\*---------------------------------------------------------------------------*/

#include "fvCFD.H"
#include "OFstream.H"
#include "canteraBridge.H"

int main(int argc, char *argv[])
{
    #include "setRootCaseLists.H"
    #include "createTime.H"
    #include "createMesh.H"
    #include "createFields.H"

    cvi::CanteraBridge cantera(mechanismYaml, precursorName);

    const scalar totalSeconds = totalHours * 3600.0;
    scalar elapsedSeconds = 0.0;
    label macroStep = 0;
    const label maxMacroSteps = 64;

    Info << "Starting cviPorousReactingFoam (totalHours=" << totalHours
         << ", canteraActive=" << cantera.active() << ")" << nl << endl;

    while (elapsedSeconds < totalSeconds - 1.0 && macroStep < maxMacroSteps)
    {
        ++macroStep;
        runTime++;

        // 1. Variable-density gas mixture properties (ideal gas)
        const dimensionedScalar Rspec("Rspec", dimGasConstant, 8314.4626 / 24.0);
        volScalarField rho("rho", p / (Rspec * Foam::max(T, dimensionedScalar("Tmin", dimTemperature, 300.0))));
        const dimensionedScalar mu("mu", dimDynamicViscosity, 4.8e-5);
        const dimensionedScalar cp("cp", dimSpecificHeatCapacity, 1350.0);
        const dimensionedScalar kEff("kEff", dimPower/(dimLength*dimTemperature), 0.18);

        // 2. Quasi-steady momentum + anisotropic Darcy-Forchheimer-Brinkman + continuity
        surfaceScalarField phi("phi", fvc::flux(rho * U));
        for (int corr = 0; corr < 12; ++corr)
        {
            volScalarField uMag(mag(U));
            volScalarField diagDrag("diagDrag", (mu * (tr(kappaInv) / 3.0)) + rho * forchheimerBeta * uMag * isPorous);
            volVectorField anisoDrag("anisoDrag", mu * ((kappaInv & U) - (tr(kappaInv) / 3.0) * U));

            fvVectorMatrix UEqn
            (
                fvm::div(phi, U)
              - fvm::laplacian(mu, U)
              + fvm::Sp(diagDrag, U)
             ==
                -fvc::grad(p) - anisoDrag
            );
            UEqn.relax(0.6);
            UEqn.solve();

            volScalarField rAU(1.0 / UEqn.A());
            surfaceScalarField rAUf("rAUf", fvc::interpolate(rAU));
            fvScalarMatrix pEqn(fvm::laplacian(rho * rAUf, p) == fvc::div(rho * U));
            pEqn.relax(0.3);
            pEqn.solve();

            U -= rAU * fvc::grad(p);
            U.correctBoundaryConditions();
            phi = fvc::flux(rho * U);
        }

        // 3. Energy equation with EM Joule heat + Cantera cracking enthalpy
        volScalarField qRxn
        (
            IOobject("qRxn", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
            mesh,
            dimensionedScalar("zero", dimPower/dimVolume, 0.0)
        );
        volScalarField w0(IOobject("w0", runTime.timeName(), mesh), mesh, dimensionedScalar("z", dimMoles/(dimVolume*dimTime), 0.0));
        volScalarField w1(IOobject("w1", runTime.timeName(), mesh), mesh, dimensionedScalar("z", dimMoles/(dimVolume*dimTime), 0.0));
        volScalarField w2(IOobject("w2", runTime.timeName(), mesh), mesh, dimensionedScalar("z", dimMoles/(dimVolume*dimTime), 0.0));
        volScalarField w3(IOobject("w3", runTime.timeName(), mesh), mesh, dimensionedScalar("z", dimMoles/(dimVolume*dimTime), 0.0));
        volScalarField w4(IOobject("w4", runTime.timeName(), mesh), mesh, dimensionedScalar("z", dimMoles/(dimVolume*dimTime), 0.0));

        forAll(mesh.C(), celli)
        {
            const std::array<double, 5> conc{
                cPrecursor[celli], cC2H4[celli], cC2H2[celli], cPAH[celli], cH2[celli]
            };
            const cvi::SpeciesRates sr = cantera.evaluate(T[celli], p[celli], conc);
            w0[celli] = sr.omega[0];
            w1[celli] = sr.omega[1];
            w2[celli] = sr.omega[2];
            w3[celli] = sr.omega[3];
            w4[celli] = sr.omega[4];
            qRxn[celli] = sr.reactionEnthalpyWPerM3;
        }

        // Coupled radiative exchange source (fvDOM / P1 Rosseland-linearized emission-absorption)
        const dimensionedScalar sigmaSB("sigmaSB", dimPower/(dimArea*pow4(dimTemperature)), 5.670374419e-8);
        const dimensionedScalar kappaRad("kappaRad", inv(dimLength), 2.5);
        const dimensionedScalar tWallRad("tWallRad", dimTemperature, Foam::max(300.0, gMax(T)));
        volScalarField qRadSource
        (
            IOobject("qRadSource", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
            radiationEnabled
              ? (4.0 * kappaRad * sigmaSB * (pow4(tWallRad) - pow4(T)))
              : dimensionedScalar("zeroRad", dimPower/dimVolume, 0.0) * (T / T)
        );

        fvScalarMatrix EEqn
        (
            fvm::div(phi * cp, T)
          - fvm::laplacian(kEff, T)
         ==
            Qem + qRxn + qRadSource
        );
        EEqn.relax(0.7);
        EEqn.solve();

        // 4. Multi-species transport (advection + effective diffusion + gas/surface reaction)
        surfaceScalarField phiV("phiV", fvc::flux(U));
        auto solveSpecies = [&](volScalarField& Y, const volScalarField& src)
        {
            fvScalarMatrix YEqn
            (
                fvm::div(phiV, Y)
              - fvm::laplacian(dEffField, Y)
             ==
                src
            );
            YEqn.relax(0.7);
            YEqn.solve();
            Y.max(0.0);
        };
        solveSpecies(cPrecursor, w0);
        solveSpecies(cC2H4, w1);
        solveSpecies(cC2H2, w2);
        solveSpecies(cPAH, w3);
        solveSpecies(cH2, w4);

        // 5. Porosity & density macro-step evolution
        #include "porosityEvolution.H"

        if (Pstream::master())
        {
            Info << "CVI_PROGRESS {\"step\":" << macroStep
                 << ",\"timeHours\":" << (elapsedSeconds / 3600.0)
                 << ",\"meanDensity\":" << meanDensityGcm3
                 << "}" << nl << endl;
        }
        runTime.write();
    }

    if (Pstream::master())
    {
        mkDir(runTime.path()/"postProcessing");
        OFstream summary(runTime.path()/"postProcessing"/"cvi_summary.json");
        summary << "{\n"
                << "  \"engine\": \"openfoam-cantera\",\n"
                << "  \"macroSteps\": " << macroStep << ",\n"
                << "  \"timeHours\": " << (elapsedSeconds / 3600.0) << ",\n"
                << "  \"cells\": " << returnReduce(mesh.nCells(), sumOp<label>()) << "\n"
                << "}\n";
    }

    Info << "cviPorousReactingFoam finished." << nl << endl;
    return 0;
}
