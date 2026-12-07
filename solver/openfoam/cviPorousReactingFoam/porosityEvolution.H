// Compute heterogeneous carbon deposition rate R_C [kg / (m^3 * s)] and adaptive macro step
const scalar epsClosed = 0.06;
const scalar eps0 = Foam::max(0.10, 1.0 - initialDensity / fiberDensity);
const scalar M_C = 0.012011;
const scalar Rgas = 8.314462618;

scalar maxEpsRate = 1e-12;
scalar sumDepVol = 0.0;
scalar sumVol = 0.0;

forAll(mesh.C(), celli)
{
    if (isPorous[celli] < 0.5)
    {
        depRate[celli] = 0.0;
        kappaInv[celli] = symmTensor::zero;
        continue;
    }

    const scalar eps = Foam::max(epsClosed, Foam::min(0.98, porosity[celli]));
    const scalar openFrac = Foam::max(0.0, (eps - epsClosed) / Foam::max(1e-6, eps0 - epsClosed));
    // Tang 2018 fiber specific surface area evolution
    const scalar sv0 = 2.0 * (1.0 - eps0) / Foam::max(1e-6, fiberRadius);
    const scalar sv = sv0 * Foam::pow(openFrac, 0.65) * (0.65 + 0.35 * (eps / eps0));

    const scalar Tk = Foam::max(300.0, T[celli]);
    const scalar h2 = Foam::max(0.0, cH2[celli]);
    const scalar c2 = Foam::max(0.0, cC2H4[celli]);
    const scalar c5 = Foam::max(0.0, cC2H2[celli]);
    const scalar c3 = Foam::max(0.0, cPAH[celli]);

    // Li / Norinaga / Deutschmann 2008 Table 1 native surface constants with H2 ratio inhibition
    const scalar kC2H4 = 72.4 * Foam::exp(-155000.0 / (Rgas * Tk)) * (1.104 / (1.104 + h2 / Foam::max(1e-6, c2)));
    const scalar kC2H2 = 13.5 * Foam::exp(-126000.0 / (Rgas * Tk)) * (3.269 / (3.269 + h2 / Foam::max(1e-6, c5)));
    const scalar kPAH  = 4.71e5 * Foam::exp(-217000.0 / (Rgas * Tk)) * (0.5887 / (0.5887 + h2 / Foam::max(1e-6, c3)));

    const scalar rMol = kineticScale * sv * (2.0 * kC2H4 * c2 + 2.0 * kC2H2 * c5 + 6.0 * kPAH * c3);
    const scalar rMass = Foam::max(0.0, M_C * rMol);
    depRate[celli] = rMass;

    const scalar epsRate = rMass / pyrocarbonDensity;
    if (epsRate > maxEpsRate) maxEpsRate = epsRate;

    // Kozeny-Carman anisotropic permeability tensor update based on fiberOrientation
    const scalar kappaBase = Foam::max(1e-15, 1.8e-10 * Foam::pow(eps, 3.0) / Foam::sqr(Foam::max(1e-3, 1.0 - eps)));
    const scalar kr = Foam::max(1e-15, kappaBase * permRadial);
    const scalar ky = Foam::max(1e-15, kappaBase * permAxial);
    if (fiberOrientation == "cylindrical-radial")
    {
        const vector& cc = mesh.C()[celli];
        const scalar rMag = Foam::hypot(cc.x(), cc.z());
        const scalar ct = rMag > 1e-12 ? cc.x() / rMag : 1.0;
        const scalar st = rMag > 1e-12 ? cc.z() / rMag : 0.0;
        const scalar invKr = 1.0 / kr;
        const scalar invKt = 1.0 / ky;
        kappaInv[celli] = symmTensor(
            invKr * ct * ct + invKt * st * st,
            0.0,
            (invKr - invKt) * ct * st,
            invKt,
            0.0,
            invKr * st * st + invKt * ct * ct
        );
    }
    else if (fiberOrientation == "planar-xy" || fiberOrientation == "axial-y")
    {
        kappaInv[celli] = symmTensor(1.0 / kr, 0.0, 0.0, 1.0 / ky, 0.0, 1.0 / kr);
    }
    else
    {
        kappaInv[celli] = symmTensor(1.0 / kappaBase, 0.0, 0.0, 1.0 / kappaBase, 0.0, 1.0 / kappaBase);
    }
    const scalar dScale = 0.5 * (diffRadial + diffAxial);
    dEffField[celli] = Foam::max(1e-7, 2.0e-4 * dScale * Foam::pow(openFrac, 1.785));

    // Soot risk proxy from PAH supersaturation & high T
    const scalar tempExcess = Foam::max(0.0, (Tk - 1340.0) / 160.0);
    sootRisk[celli] = Foam::min(1.0, 0.45 * tempExcess + 0.55 * Foam::min(1.0, c3 / 0.05));
}

const scalar remSeconds = Foam::max(0.0, totalHours * 3600.0 - elapsedSeconds);
const scalar dtMacro = Foam::min(remSeconds, Foam::max(60.0, maxDeltaEps / Foam::max(1e-12, maxEpsRate)));

forAll(mesh.C(), celli)
{
    if (isPorous[celli] < 0.5) continue;
    const scalar dRho = Foam::min(
        (porosity[celli] - epsClosed) * pyrocarbonDensity,
        depRate[celli] * dtMacro
    );
    rhoFelt[celli] += Foam::max(0.0, dRho);
    porosity[celli] = Foam::max(epsClosed, porosity[celli] - Foam::max(0.0, dRho) / pyrocarbonDensity);
    sumDepVol += rhoFelt[celli] * mesh.V()[celli];
    sumVol += mesh.V()[celli];
}

elapsedSeconds += dtMacro;
reduce(sumDepVol, sumOp<scalar>());
reduce(sumVol, sumOp<scalar>());
const scalar meanDensityGcm3 = (sumVol > 0 ? (sumDepVol / sumVol) / 1000.0 : initialDensity / 1000.0);
