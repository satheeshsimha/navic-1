import numpy as np
import struct
from fractions import Fraction
import math
import scipy.constants as sciconst
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d
from mpl_toolkits.mplot3d import Axes3D
from scipy.fftpack import fft
import scipy.signal
from sk_dsp_comm import fec_conv as fec    
from numpy_ringbuffer import RingBuffer
from random import *
from ldpc import bp_decoder
import navic_l1_tx_sim as l1


output_file = "navic_l1_tx_sim.bin"
dataCodeLength = 10230
pilotCodeLength = 10230
pilotOverlayCodeLength = 1800
codeFreqBasis = 1.023e6
coh_int = 1
non_coh_int = 10


bufsize_power_estimation = 10  # number of samples to be considred for estimating SNR
cn0_min = 25 # Min  Squared Signal-to-Noise Variance estimator in db-Hz
detector_threshold = 0.85 # Phase lock detector threshold
lock_fail_counter_threshold = 25 #Maximum value for the lock fail counter
lock_counter_threshold = 20



#sampleRate = 10*codeFreqBasis
sampleRate = 4096000
samples_in_10ms = int(sampleRate*0.01)
samplePeriod = 1/sampleRate
symbolRate = 100
#satId is the satellite ID for multiple satellites to track
satId = np.array([1,12,3,4,11,15,13,10])
# satId = np.array([10])
print(satId)
numChannel = len(satId)



fShift = np.array([528.36 ,458.36 ,545.639 ,325.256,19.369, 652.369,458.69,63.36])
# fShift = np.array([63.36])
print(fShift)
delays = np.array([0.120235, 0.1255965,0.1288956,0.1216369,0.115693,0.1233693,0.1243693,0.1253693])
# delays = np.array([0.1253693])
sigDelay = (delays*sampleRate)%(sampleRate*0.01)
print(sigDelay)
dynamicDelayRange = 50
staticDelay = np.round(sigDelay - dynamicDelayRange)


PLLIntegrationTime = 10e-3
PLLNoiseBandwidth = 18 # In Hz
#PLLNoiseBandwidth = 18 # In Hz
#FLLNoiseBandwidth = 4 # In Hz
FLLNoiseBandwidth = 2 # In Hz
DLLNoiseBandwidth = 1  # In Hz


#simulation duration, steps at which values are recorded(here for every 10ms)
simDuration = 1

#timeStep = 1
timeStep = PLLIntegrationTime
numSteps = round(simDuration/timeStep)
samplePerStep = int(timeStep/samplePeriod)


codeTable_data = l1.genNavicCaTable_Data(sampleRate, dataCodeLength,codeFreqBasis, satId)
codeTableSampCnt_data = len(codeTable_data)


codeTable_pilot = l1.genNavicCaTable_Pilot(sampleRate, pilotCodeLength,codeFreqBasis,  satId)
codeTableSampCnt_pilot = len(codeTable_pilot)


#codeTable_pilot_overlay = genNavicCaTable_Pilot_Overlay(sampleRate, pilotOverlayCodeLength,symbolRate,satId)
#codeTableSampCnt_pilot_overlay = len(codeTable_pilot_overlay)

c = sciconst.speed_of_light
fe = 1575.45e6;              
Dt = 19;                     
DtLin = 10**(Dt/10)
Dr = 4;                      
DrLin = 10**(Dr/10)
Pt = 44.8;                   
                   
           

sqrtPr = np.sqrt(Pt*DtLin*DrLin)*(1/(4*np.pi*(fe+fShift)*delays))
rms = lambda x: np.sqrt(np.mean(np.abs(x)**2, axis=0)) 

# datagen = l1.NavicDataGen(symbolRate, sampleRate, numChannel)
# navic_raw_data = datagen.GetDataStream()
# pilotOverlayCodegen = l1.PilotOverlayBitGen(satId, pilotOverlayCodeLength, symbolRate, sampleRate)
# modulator = l1.NavicL5sModulator(sampleRate)
istep = 0
waveform = []
final_waveform = []
final_waveform = np.array(final_waveform)
error_counter = np.zeros(45)
original_doppler_arr = np.array([550,450,550,300,0,650,500,0])
original_codephase_arr = np.array([963,22924,36437,6705,23319,13801,17897,21993])
# original_codephase_arr = np.array([21993])
waveform = np.zeros(10*samples_in_10ms, dtype=complex)


with open("results.txt", "w") as f:
    for snr in range(-33,10,1):
        noise_power = 10**(-snr/10)
        sigma = np.sqrt(noise_power)
        for iter in range(2500):
            idx = 0
            channelpfo = l1.PhaseFrequencyOffset(numChannel,sampleRate)
            channelstatd = l1.IntegerDelay(staticDelay)
            channelvard = l1.FractionalDelay(1, 65535)
            datagen = l1.NavicDataGen(symbolRate, sampleRate, numChannel)
            navic_raw_data = datagen.GetDataStream()
            pilotOverlayCodegen = l1.PilotOverlayBitGen(satId, pilotOverlayCodeLength, symbolRate, sampleRate)
            modulator = l1.NavicL5sModulator(sampleRate)
            for istep in range(non_coh_int):
                #Navigation Data
                navdata = datagen.GenerateBits(timeStep)
            
                #Pilot Overlay Code
                pilotOverlayCode = pilotOverlayCodegen.GenerateBits(timeStep)
                
                #Baseband modulation
                iqsig = modulator.Modulate(navdata,codeTable_data[:,np.arange(numChannel)],codeTable_pilot[:,np.arange(numChannel)],pilotOverlayCode)
                
                # Doppler shift
                doppsig = channelpfo.Offset(iqsig, fShift)
                
                # Delay
                staticDelayedSignal = channelstatd.Delay(doppsig)
                leftoutDelay = sigDelay - staticDelay
                delayedSig = channelvard.Delay(staticDelayedSignal, leftoutDelay)
                
                # Power scaling
                scaledSig = l1.PowerScale(delayedSig, sqrtPr)
                
                # Add signals from each channel
                resultsig = np.sum(scaledSig, axis=1)
                sqrt_sig_power = np.linalg.norm(resultsig)/(np.sqrt(len(resultsig)))
                resultsig = resultsig/sqrt_sig_power
                
                # Generate noise
                noisesig = (np.random.normal(scale=sigma, size=(samplePerStep, )) + 1j*np.random.normal(scale=sigma, size=(samplePerStep, )))/(2**0.5)
                rxwaveform = resultsig  + noisesig
                waveform[idx:idx+len(rxwaveform)] = rxwaveform
                idx += len(rxwaveform)


            fMin = -1000
            fMax = 1000 
            fStep = 50
            fSearch = np.arange(fMin, fMax + fStep , fStep)


            
            for prnId in range(numChannel):
                # acq stage 1
                fSearch = np.arange(fMin, fMax + fStep , fStep)
                status, codePhase, doppler,pnr = l1.navic_pcps_acquisition(
                                            waveform, 
                                            codeTable_pilot[np.arange(0, samples_in_10ms)%codeTableSampCnt_pilot, prnId],
                                            codeTable_data[np.arange(0, samples_in_10ms)%codeTableSampCnt_data, prnId],
                                            sampleRate ,fSearch,coh_int, non_coh_int,samples_in_10ms, 0
                                        )
                # acq stage 2
                fSearch = np.array([doppler - 50, doppler - 25, doppler ,doppler + 25 ,doppler + 50])
                status1, codePhase1, doppler1,pnr1 = l1.navic_pcps_acquisition(
                                            waveform, 
                                            codeTable_pilot[np.arange(0, samples_in_10ms)%codeTableSampCnt_pilot, prnId],
                                            codeTable_data[np.arange(0, samples_in_10ms)%codeTableSampCnt_data, prnId],
                                            sampleRate ,fSearch,coh_int, non_coh_int,samples_in_10ms, 0
                                        )
               # print(f"PRN ID {satId[prnId]} Status:{status1} first Doppler:{doppler}  updated Doppler:{doppler1}  first Code-Phase:{codePhase} updated Code-Phase:{codePhase1} PNR = {pnr} updated PNR = {pnr1}  ")
                if((codePhase1 != original_codephase_arr[prnId]) or (np.abs(doppler1 - fShift[prnId]) > 50) or (status1 == False)):
                    error_counter[snr+25] = error_counter[snr+25]+1
            print(f"iter = {iter} snr = {snr} error = {error_counter[snr+25]}", file=f)
            #print( "----------",f"iter = {iter} snr = {snr} error = {error_counter[snr+25]}","------------")
            f.flush()   

    print(error_counter,file = f)


