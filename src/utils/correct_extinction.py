import os
import pandas as pd
from utils.sfdmap import SFDMap
import extinction
import numpy as np

data_path = os.path.join(os.path.abspath(os.path.join(os.getcwd(), '..')), "data")


def correction(data, aper="iso", ra="RA", dec="DEC", feat=[]):
    
    chunk = data.copy(deep=True)

    m = SFDMap(os.path.join(data_path, 'dustmaps'))
    EBV = m.ebv(chunk[ra], chunk[dec])

    # Obtendo A_v nesta mesma posição
    AV  = m.ebv(chunk[ra], chunk[dec])*3.1

    # Calculando a extinção em outros comprimentos de onda
    # Utilizando a lei de extinção de Cardelli, Clayton & Mathis.
    
    lambdas_dict = {'u_'+aper: 3536, 'J0378_'+aper: 3770, 'J0395_'+aper: 3940, 'J0410_'+aper: 4094,
                    'J0430_'+aper: 4292, 'g_'+aper: 4751, 'J0515_'+aper: 5133, 'r_'+aper: 6258,
                    'J0660_'+aper: 6614, 'i_'+aper: 7690, 'J0861_'+aper: 8611, 'z_'+aper: 8831,
                    'W1_MAG': 33526, 'W2_MAG': 46028, 'Gmag': 6220}
    
    lambdas = []
    for mag in feat:
        lambdas.append(lambdas_dict[mag])
    lambdas = np.array(lambdas, dtype=float)

    extinctions = []
    for i in range(len(AV)):
        extinctions.append(extinction.ccm89(lambdas, AV[i], 3.1))

    extinction_df = pd.DataFrame(extinctions, columns=feat)
    chunk = chunk.reset_index(drop=True)

    mask_99 = chunk[feat]==99
    chunk[feat] = chunk[feat].sub(extinction_df)
    chunk[feat] = chunk[feat].mask(mask_99, other=99)
    chunk.index = data.index
    
    return chunk

def correction_old(data, aper, ra="RA", dec="DEC", splus_bands=True, sdss_bands=True, wise_bands=True):
    chunk = data.copy(deep=True)

    splus, _ = list_splus(aper=aper)

    features = []
    all_lambdas = []
    m = SFDMap(os.path.join(data_path, 'dustmaps'))
    EBV = m.ebv(chunk[ra], chunk[dec])

    # Obtendo A_v nesta mesma posição
    AV  = m.ebv(chunk[ra], chunk[dec])*3.1

    if splus_bands:
    # Calculando a extinção em outros comprimentos de onda
    # Utilizando a lei de extinção de Cardelli, Clayton & Mathis.
        Lambdas_splus = np.array([3536, 3770, 3940, 4094, 4292, 4751, 5133, 6258, 6614, 7690, 8611, 8831])
        features.append(splus)
        all_lambdas.append(Lambdas_splus)
    if wise_bands:
        Lambdas_wise = np.array([33526.00, 46028.00])
        features.append(wise)
        all_lambdas.append(Lambdas_wise)
    if sdss_bands:
        Lambdas_sdss = np.array([3543, 4770, 6231, 7625, 9134])
        features.append(sdss)
        all_lambdas.append(Lambdas_sdss)

    all_lambdas = np.concatenate(all_lambdas)
    features = np.concatenate(features)
    
    Extinctions = []
    for i in range(len(AV)):
        Extinctions.append(extinction.ccm89(all_lambdas, AV[i], 3.1))

    Extinction_DF = pd.DataFrame(Extinctions, columns=features)
    chunk = chunk.reset_index(drop=True)

    mask_99 = chunk[features]==99
    chunk[features] = chunk[features].sub(Extinction_DF)
    chunk[features] = chunk[features].mask(mask_99, other = 99)
    return chunk
