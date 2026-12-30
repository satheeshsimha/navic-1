import numpy as np
from fractions import Fraction
import math
import scipy.constants as sciconst
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d
from mpl_toolkits.mplot3d import Axes3D
from scipy.fftpack import fft
import scipy.signal as signal
from sk_dsp_comm import fec_conv as fec     #pip/pip3 install scikit-dsp-comm
from numpy_ringbuffer import RingBuffer
from random import *
from ldpc import bp_decoder
from scipy.interpolate import interp1d
from scipy.signal import correlate
import navic_l1_utils as l1






#This class is used to estimate SNR and Phase lock indicator
# https://gnss-sdr.org/docs/sp-blocks/tracking/#fn:Petovello10 : Implemented the Code Lock 
# Indicator and Phase lock Indicator as per the link
class LockIndicator():
    def __init__(self, size, sample_rate, code_length):
      self.buf = RingBuffer(capacity = size, dtype=np.complex_)
      self.sample_rate = sample_rate
      self.code_length = code_length

    def addVal(self,val):
        self.buf.append(val)
    def CN0_cap(self):
        l = len(self.buf)
        if (l == self.buf._capacity):
              estimated_sig_power = np.mean(np.abs(np.imag(self.buf)))**2
              estimated_total_power = np.mean(np.abs(self.buf)**2)
              if ((estimated_total_power - estimated_sig_power) != 0):
                rho_cap =  (estimated_sig_power)/(estimated_total_power - estimated_sig_power)
                CN0_cap = 10* math.log10(rho_cap) + 10*math.log10(self.sample_rate/2.0) - 10*math.log10(self.code_length)
                return CN0_cap   
              else : 
                return 0   
        else : 
            return np.NAN
    def phase_lock_indicator(self) :
        pli = 0
        l = len(self.buf)
        if (l == self.buf._capacity):
            a = np.sum(np.real(self.buf))**2
            b = np.sum(np.imag(self.buf))**2
            # a = np.sum(np.imag(self.buf))**2
            # b = np.sum(np.real(self.buf))**2
            if ((a+b) != 0 ):
                pli =  (a-b)/(a+b)
            return pli  
        else : 
            return np.NAN


class NavicTracker:
    def __init__(self, prnId ):
        # Public, tunable properties
        self.InitialCodePhaseOffset = 0
        self.InitialDopplerShift = 0
        self.DisablePLL = False
        self.PLLIntegrationTime = 10  # In milliseconds
        self.CodePeriod = 10 # In milliseconds
        self.corr_count = 0

        # Signal properties
        self.PRNID = prnId
        self.CenterFrequency = 0
        self.SampleRate = 38.192e6  # In Hz
        

        # Properties of carrier tracking loops
        self.FLLOrder = 1
        self.PLLOrder = 2
        self.FLLNoiseBandwidth = 4
        self.PLLNoiseBandwidth = 18
        
        # Properties of code tracking loop
        self.DLLOrder = 2
        self.DLLNoiseBandwidth = 1

        # Pre-computed constants
        self.ChipRate = 1.023e6  # Chip rate of C/A-code

        # FLL properties
        self.pFLLNaturalFrequency = None
        self.pFLLGain1 = None
        self.pFLLGain2 = None
        self.pFLLGain3 = None
        self.pFLLWPrevious1 = 0
        self.pFLLWPrevious2 = 0
        self.pFLLNCOOut = 0
        
        # PLL properties
        self.pPLLNaturalFrequency = None
        self.pPLLGain1 = None
        self.pPLLGain2 = None
        self.pPLLGain3 = None
        self.pPLLWPrevious1 = 0
        self.pPLLWPrevious2 = 0
        self.pPLLNCOOut = 0
        self.pPreviousPhase = 0
        self.pPreviousPhErr = 0
        self.pPLLIntegrate = 0

        # DLL properties
        self.pDLLGain1 = None
        self.pDLLGain2 = None
        self.pDLLGain3 = None
        self.pDLLWPrevious1 = 0
        self.pDLLNCOOut = 0
        self.pDLLNaturalFrequency = None
        

        # General properties
        self.pNumIntegSamples = None
        self.pSamplesPerChip = None
        self.pReferenceCode = None
        self.pNumSamplesToAppend = 0
        self.pBuffer = None
        #self.pBuffer_data = None
        self.numSamplesPerCodeBlock = 0
        self.alpha = 0.6 # Pilot Discriminator weight
        self.correction = 0
        
        #Code Tables
        
        
        self.dataCodeLength = 10230
        self.codeTable_data = l1.genNavicCaCode_Data(self.PRNID).astype(float)
        self.codeTable_pilot = l1.genNavicCaCode_Pilot(self.PRNID).astype(float)
        self.propmptCode_Pilot_CurrentIndex = 0
        self.propmptCode_Data_CurrentIndex = 0
        
        
        #Subcarrier
        self.subcarrierFrequency = 1.023e6 # Subcarrier frequency
        epsilon1 = self.subcarrierFrequency*1/(100*self.SampleRate)
        self.subCarrPhase1 = 0 
        self.subCarrPhase2 = 0
        self.subCarrier11 = None
        self.subCarrier61 = None
        self.BOC11_prncode_pilot = None
        self.BOC11_prncode_data  = None
        
        
        #SNR Calculation for Code lock indicator and Phase lock indicator
        self.bufsize_power_estimation = 10
        self.lock_fail_counter = 0
        self.lock_fail_counter_threshold = 50

        #Kalaman Filter Settings for Frequency Error estimate
        self.state_estimate_freq = 0.0
        self.state_covariance_freq = 1.0
        self.process_covariance_freq = 20**2 #0.01**2
        self.measurement_covariance_freq = 100*2 #0.1**2
        
        #Kalaman Filter Settings for Phase Error estimate
        self.state_estimate_phase = 0.0
        self.state_covariance_phase = 1.0
        self.process_covariance_phase = 0.5**2 #0.01**2
        self.measurement_covariance_phase = 1*2 #0.1**2
        
        #parameters for fine delay
        self.space_left_in_20msbuf = 0
        self.samples_left_in_temp_buf = 0
        self.curr_len_20msbuf = 0
        self.current_copy_index = 0
        self.remaining_samples = 0
        self.sample_count = 0 
        
        # reset the correlator output
        self.y_pilot = 0 +1j*0
        self.y_data = 0 +1j*0
        self.Correlators = 0
        
        self.subCarrArray = np.tile([1,-1],self.dataCodeLength)
        
        self.early_late_spacing = 0.1
        self.very_early_very_late_spacing = 0.45
        
        

    def circular_block_access(self, arr, start_index, block_size):
        result = []
        array_length = len(arr)
    
        # Iterate through the block
        for i in range(start_index, start_index + block_size):
        # Wrap around the index if it exceeds the array length
            index = i % array_length
            result.append(arr[index])
    
        return np.array(result)

    
    def setupImpl(self, dataCodeLength, U, cn0_min, detector_threshold, lock_fail_counter_threshold):

        # Perform one-time calculations, such as computing constants
        self.pNumIntegSamples = round(self.SampleRate*self.PLLIntegrationTime*1e-3)
        # PLLIntegrationTime is in milliseconds. Hence multiply by 1e-3 to get it into sec

        # Calculate loop parameters for DLL
        if self.DLLOrder == 1: # Table 8.23 in Kaplan 3rd edition [1]
            self.pDLLNaturalFrequency = self.DLLNoiseBandwidth/0.25
            self.pDLLGain1 = self.pDLLNaturalFrequency
        elif self.DLLOrder == 2:
            self.pDLLNaturalFrequency = self.DLLNoiseBandwidth/0.53
            self.pDLLGain1 = self.pDLLNaturalFrequency**2
            self.pDLLGain2 = self.pDLLNaturalFrequency*1.414
        else: # self.DLLOrder == 3
            self.pDLLNaturalFrequency = self.DLLNoiseBandwidth/0.7845
            self.pDLLGain1 = self.pDLLNaturalFrequency**3
            self.pDLLGain2 = (self.pDLLNaturalFrequency**2)*1.1
            self.pDLLGain3 = self.pDLLNaturalFrequency*2.4

        # Calculate loop parameters for FLL
        if self.FLLOrder == 1: # Table 8.23 in Kaplan 3rd edition [1]
            self.pFLLNaturalFrequency = self.FLLNoiseBandwidth/0.25
            self.pFLLGain1 = self.pFLLNaturalFrequency
        elif self.FLLOrder == 2:
            self.pFLLNaturalFrequency = self.FLLNoiseBandwidth/0.53
            self.pFLLGain1 = self.pFLLNaturalFrequency**2
            self.pFLLGain2 = self.pFLLNaturalFrequency*1.414
        else: # self.FLLOrder == 3
            self.pFLLNaturalFrequency = self.FLLNoiseBandwidth/0.7845
            self.pFLLGain1 = self.pFLLNaturalFrequency**3
            self.pFLLGain2 = (self.pFLLNaturalFrequency**2)*1.1
            self.pFLLGain3 = self.pFLLNaturalFrequency*2.4

        # Calculate loop parameters for PLL
        if self.PLLOrder == 1: # Table 8.23 in Kaplan 3rd edition [1]
            self.pPLLNaturalFrequency = self.PLLNoiseBandwidth/0.25
            self.pPLLGain1 = self.pPLLNaturalFrequency
        elif self.PLLOrder == 2:
            self.pPLLNaturalFrequency = self.PLLNoiseBandwidth/0.53
            self.pPLLGain1 = self.pPLLNaturalFrequency**2
            self.pPLLGain2 = self.pPLLNaturalFrequency*1.414
        else: # self.PLLOrder == 3
            self.pPLLNaturalFrequency = self.PLLNoiseBandwidth/0.7845
            self.pPLLGain1 = self.pPLLNaturalFrequency**3
            self.pPLLGain2 = (self.pPLLNaturalFrequency**2)*1.1
            self.pPLLGain3 = self.pPLLNaturalFrequency*2.4
        
        #Lock Indicator parameters for Power Estimation and Phase Lock Indicator
        self.dataCodeLength = dataCodeLength
        self.bufsize_power_estimation = U
        self.lock_indicator = LockIndicator(self.bufsize_power_estimation,self.SampleRate , self.dataCodeLength)
        self.CN0_min = cn0_min 
        self.carrier_lock_detector_threshold = detector_threshold
        self.lock_fail_counter_threshold = lock_fail_counter_threshold
        #self.updatePromptCode()
        
        self.extra_delay = 0
       
        self.remcode_pilot = 0
        self.old_remcode_pilot = 0
        self.remcode_data = 0
        self.old_remcode_data = 0
        
        self.remcarr = 0
        self.old_remcarr = 0
        self.currnsamp = self.pNumIntegSamples
        self.codeFreq = self.ChipRate
        self.carrierFrequency = self.InitialDopplerShift + self.CenterFrequency
        self.carrfreq = self.carrierFrequency
        
        #variables related to fine delay correction
        self.space_left_in_20msbuf = 0
        self.samples_left_in_temp_buf = 0
        self.current_copy_index = self.InitialCodePhaseOffset
        self.remaining_samples = 0
        self.samp_20msec_buff = np.array(self.pNumIntegSamples*2, dtype = complex)
        self.temp_buff  = np.array(self.pNumIntegSamples, dtype = complex) 
        self.curr_len_20msbuf = 2 * self.pNumIntegSamples
        
        self.pSamplesPerChip = self.SampleRate / self.ChipRate
        self.numSamplesPerCodeBlock = self.SampleRate * 10e-3 # As each code block is of 10e-3 seconds
        #self.prnCode_InitialSetup()  # Create subcarrier * prncode
    
    def prnCode_InitialSetup(self):
        indexArray = 0.5*np.arange(2*self.dataCodeLength)
        indexArray = indexArray.astype(int)
        
        prncode_pilot = self.codeTable_pilot[indexArray]
        prncode_data = self.codeTable_data[indexArray]
        
        alpha = (6/11)**0.5
        gamma = (4/11)**0.5
        
        self.BOC11_prncode_pilot = alpha*self.subCarrArray*(1-2*prncode_pilot)
        self.BOC11_prncode_data  = gamma*self.subCarrArray*(1-2*prncode_data)
        
    
    def finedealy_correction(self,samp):
    
        #local_samp = np.copy(samp) #copy samp  to the dummy array
        #Copy the samples of length "currn_samp" from starting index "current_copy_index" from 20msec buff to running_samp array*/
        running_samp = np.copy(self.samp_20msec_buff[self.current_copy_index:self.current_copy_index+self.currnsamp])
   
        #If the required samples are not there in 20msec buffer append zeros at that place*/
        if (self.curr_len_20msbuf < self.currnsamp):
            np.append(running_samp, [0]*(self.currnsamp-self.curr_len_20msbuf))
            self.current_copy_index += self.curr_len_20msbuf
        else :
            self.current_copy_index += self.currnsamp
            
        self.remaining_samples = self.curr_len_20msbuf - self.current_copy_index

        # Move remaining samples in 20msec buff  to the front of twenty_ms_buf */
        if (self.remaining_samples > 0):
            self.samp_20msec_buff[:self.remaining_samples] = self.samp_20msec_buff[self.current_copy_index:self.current_copy_index+self.remaining_samples]
        
        #update the parameters
        self.curr_len_20msbuf = self.remaining_samples
        self.current_copy_index = self.remaining_samples
        self.space_left_in_20msbuf = 2 * self.pNumIntegSamples - self.remaining_samples

        if (self.space_left_in_20msbuf > 0) :

            if ((self.samples_left_in_temp_buf > 0) and (self.space_left_in_20msbuf >= self.samples_left_in_temp_buf)) :
        
                self.samp_20msec_buff[self.current_copy_index:self.current_copy_index+self.samples_left_in_temp_buf] = self.temp_buff[self.pNumIntegSamples-self.samples_left_in_temp_buf:]
                self.curr_len_20msbuf += self.samples_left_in_temp_buf
                self.space_left_in_20msbuf -= self.samples_left_in_temp_buf
                self.current_copy_index += self.samples_left_in_temp_buf
                self.samples_left_in_temp_buf = 0
        
            elif ((self.samples_left_in_temp_buf > 0) and (self.space_left_in_20msbuf < self.samples_left_in_temp_buf)) :
                self.samp_20msec_buff[self.current_copy_index:self.current_copy_index+self.space_left_in_20msbuf] = self.temp_buff[self.pNumIntegSamples-self.samples_left_in_temp_buf:self.pNumIntegSamples-self.samples_left_in_temp_buf+self.space_left_in_20msbuf]
                self.samples_left_in_temp_buf -= self.space_left_in_20msbuf
                self.current_copy_index += self.space_left_in_20msbuf
                self.curr_len_20msbuf += self.space_left_in_20msbuf
                self.space_left_in_20msbuf = 0

        if (self.space_left_in_20msbuf > 0):
            #Now we have to fill up the remainig "space_left_in_20msbuf" in 20ms buf
            #read the 10msec of samples from file to temp buff */
            self.temp_buff = np.copy(samp)

            #fill up newly copied 10msec samples into remaining space of 20msbuf
            if (self.space_left_in_20msbuf >= self.pNumIntegSamples):
                self.samp_20msec_buff[self.current_copy_index:self.current_copy_index+self.pNumIntegSamples] = self.temp_buff
                self.space_left_in_20msbuf -= self.pNumIntegSamples
                self.current_copy_index += self.pNumIntegSamples
                self.curr_len_20msbuf += self.pNumIntegSamples
                self.samples_left_in_temp_buf = 0
            else :
                self.samp_20msec_buff[self.current_copy_index:self.current_copy_index+self.space_left_in_20msbuf] = self.temp_buff[:self.space_left_in_20msbuf]
                self.curr_len_20msbuf += self.space_left_in_20msbuf
                self.samples_left_in_temp_buf = self.pNumIntegSamples - self.space_left_in_20msbuf
                self.current_copy_index += self.space_left_in_20msbuf
                self.space_left_in_20msbuf = 0
        
        self.current_copy_index = 0

        return running_samp
    
    

    def new_prn_code_interpolation(self, output_prn_code_pilot, output_prn_code_data,ci, coff, n, len):

            #make the initial_code_offet in range of (0,len)
            alpha = (6/11)**0.5
            gamma = (4/11)**0.5
            #val = int(self.Correlators/2)
            
            coff -= np.floor(coff / len) * len
            temp = coff
            #printf("coff = %.9f  ci = %.9f\n",coff,ci);
            for i in range(n):
            
                if (coff >= len):
                    coff -= len
                chip_index = int(coff)
                sub_index  = int(2 * coff)  # BOC(1,1) has 2x subcarrier per chip

                output_prn_code_pilot[i] = alpha * self.subCarrArray[sub_index] * (1 - 2 * self.codeTable_pilot[chip_index])
                output_prn_code_data[i]  = gamma * self.subCarrArray[sub_index] * (1 - 2 * self.codeTable_data[chip_index])
                coff += ci
            
            #coff = temp + ci*(n+2*val)
            coff = coff -len
            # coff -= np.floor(coff / len) * len
            
            # return coff - val*ci
            return coff
    
    def new_prn_code_interpolation1(self, output_prn_code_pilot, output_prn_code_data,ci, coff, n, len):

        alpha = 1
        gamma =  1
                
        #wrap into [0,len]
        coff %= len

        ##Generate sample by sample replica vectors
        samp_idx = np.arange(n, dtype=np.float64)
        a = samp_idx*ci
        phase_P    = (coff + a) % len  
        chip_index_P   = phase_P.astype(int)
        sub_index_P    = (2*phase_P).astype(int)      
        output_prn_code_pilot[:] = alpha * self.subCarrArray[sub_index_P] * (1 - 2 * self.codeTable_pilot[chip_index_P])
        output_prn_code_data[:]  = gamma * self.subCarrArray[sub_index_P] * (1 - 2 * self.codeTable_data[chip_index_P])
        coff_next = phase_P[-1] + ci - len
        return coff_next
    
    
    def stepImpl(self, u, iter):
        # Implement algorithm. Calculate y as a function of input u and
        # discrete states.
        
        np.set_printoptions(precision=5,suppress = True) 
        self.currnsamp = round((self.dataCodeLength - self.remcode_pilot)/(self.codeFreq/self.SampleRate))
        #print(iter,"currnsamp=",self.currnsamp,"remcode=",self.remcode_pilot,"code freq=",self.codeFreq,"\n")
        
        #Apply fine delay correction
        local_u = self.finedealy_correction(u)
        
        # Buffer the input
        integtime = self.PLLIntegrationTime*1e-3 # PLLIntegrationTime is in milliseconds. Hence multiply by 1e-3 to get it into sec
        
        #copy the previous integrated values to the old values
        self.old_y_pilot = self.y_pilot
        self.old_y_data = self.y_data
        
        
        # reset the correlator output
        self.y_pilot = 0 +1j*0
        self.y_data = 0 +1j*0
        
        
        self.old_remcode_pilot = self.remcode_pilot
        self.old_remcode_data = self.remcode_data
        
        self.old_remcarr = self.remcarr
        
        # Carrier wipe-off
        fc = self.CenterFrequency + self.InitialDopplerShift + self.pFLLNCOOut
        t = np.arange(round(self.currnsamp)+1)/self.SampleRate
        
        phases = (2*np.pi*fc*t + self.old_remcarr + self.pPLLNCOOut )
        iqsig = local_u * np.exp(-1j*phases[:-1])
        
        #self.remcarr = (2*np.pi*fc*self.currnsamp/self.SampleRate+ self.old_remcarr)%(2*np.pi) 
        self.remcarr = ((phases[-1]) - self.pPLLNCOOut)%(2*np.pi) 
        
        prn_code_prompt_pilot = np.zeros(self.currnsamp)
        prn_code_prompt_data = np.zeros(self.currnsamp)
    
        self.remcode_pilot = self.new_prn_code_interpolation1(prn_code_prompt_pilot,prn_code_prompt_data,
                                                              (1/self.SampleRate) * self.codeFreq, 
                                                              self.old_remcode_pilot, self.currnsamp, 
                                                              self.dataCodeLength)
        
        numSamples_Early_Late_Chip = round(self.pSamplesPerChip*self.early_late_spacing)
        numSamples_VeryEarly_VeryLate_Chip = round(self.pSamplesPerChip*self.very_early_very_late_spacing )
                
        prn_code_very_early_pilot = np.roll(prn_code_prompt_pilot, numSamples_VeryEarly_VeryLate_Chip )
        prn_code_early_pilot = np.roll(prn_code_prompt_pilot, numSamples_Early_Late_Chip)
        prn_code_late_pilot = np.roll(prn_code_prompt_pilot, -numSamples_Early_Late_Chip)
        prn_code_very_late_pilot = np.roll(prn_code_prompt_pilot, -numSamples_VeryEarly_VeryLate_Chip)
        
        
        
        iq_ve_pilot = iqsig*prn_code_very_early_pilot
        iq_e_pilot = iqsig*prn_code_early_pilot
        iq_p_pilot = iqsig*prn_code_prompt_pilot
        iq_l_pilot = iqsig*prn_code_late_pilot
        iq_vl_pilot = iqsig*prn_code_very_late_pilot
        
        integeval_pilot = np.mean(iq_e_pilot)
        integlval_pilot = np.mean(iq_l_pilot)
        integveval_pilot = np.mean(iq_ve_pilot)
        integvlval_pilot = np.mean(iq_vl_pilot)
        integpval_pilot=np.mean(iq_p_pilot)
        
        iq_p_data = iqsig*prn_code_prompt_data
        integpval_data= np.mean(iq_p_data)
        

        #Extract Data for Pilot Channel
        self.y_pilot = integpval_pilot
        
        #Extract Data from Data Channel
        self.y_data = integpval_data
        
        if len(iq_p_pilot) % 2 != 0: # Odd number of samples
            fllin_pilot = np.mean(np.reshape(np.concatenate([iq_p_pilot, [0]]), (2, -1)).T, axis=0) # Append a zero
            #fllin_pilot = np.mean(np.reshape(np.concatenate([remove_overlay, [0]]), (2, -1)).T, axis=0)
        else:
            fllin_pilot = np.mean(iq_p_pilot.reshape((2, -1)).T, axis=0)
       
        

        
        
        # FLL discriminator Pilot
        fqyerr = 0
        fqyerr_pilot =0
        fqyerr_data = 0
        
        # FLL discriminator Pilot
        phasor_pilot = np.conj(fllin_pilot[0])*fllin_pilot[1]
        
        fqyerr_pilot =  np.angle(phasor_pilot)/(np.pi*integtime)        
        fqyerr = fqyerr_pilot
        
        #First Oder FLL
        fqynco = self.pFLLNCOOut + integtime*fqyerr*self.pFLLGain1
        self.pFLLNCOOut = fqynco
        
        # PLL discriminator
        pherr_pilot = 0
        pherr_data = 0
        
        if self.DisablePLL:
            pherr_pilot = 0
            pherr_data = 0
        else:
            if (np.real(integpval_pilot) != 0 ) :
                if (np.real(integpval_pilot) < 0):
                    Q = -np.imag(integpval_pilot)
                    I = -np.real(integpval_pilot)
                    pherr_pilot = np.arctan2(Q,I)
                elif (np.real(integpval_pilot) > 0) :
                    Q = np.imag(integpval_pilot)
                    I = np.real(integpval_pilot)
                    pherr_pilot = np.arctan2(Q,I)
                else:
                    pherr_pilot = np.pi/2.0


        pherr = pherr_pilot
            
        # # PLL loop filter
        if self.PLLOrder == 3:
            # 1st integrator
            wcurrent = pherr*self.pPLLGain1*integtime + self.pPLLWPrevious1
            integ1out = (wcurrent + self.pPLLWPrevious1)/2 + pherr*self.pPLLGain2
            self.pPLLWPrevious1 = wcurrent # Acceleration accumulator

            # 2nd integrator
            wcurrent = integ1out*integtime + self.pPLLWPrevious2
            loopfilterout = (wcurrent + self.pPLLWPrevious2)/2 + pherr*self.pPLLGain3
            self.pPLLWPrevious2 = wcurrent # Velocity accumulator
        elif self.PLLOrder == 2:
        
            #2nd Order PLL
            self.pPLLIntegrate += self.pPLLGain1*integtime*(pherr + self.pPLLWPrevious1)/2 + (pherr-self.pPLLWPrevious1)*self.pPLLGain2
            loopfilterout =   self.pPLLIntegrate
            self.pPLLWPrevious1 = pherr 

        #PLL NCO
        phnco = self.pPLLNCOOut + integtime*loopfilterout
        
        self.pPLLNCOOut = phnco
        #self.pPLLWPrevious1 = pherr
        
        
        # DLL discriminator Pilot
        delayerr_pilot = 0
        E_pilot = np.linalg.norm([integeval_pilot, integveval_pilot])
        L_pilot = np.linalg.norm([integlval_pilot, integvlval_pilot])
        
         
        if ( (E_pilot + L_pilot ) != 0) :
                delayerr_pilot = (E_pilot - L_pilot )/((E_pilot + L_pilot )) # Non-coherent early minus late normalized detector
                
        #delayerr_pilot = (0.25*(abs_ve-abs_vl)/(abs_ve+abs_vl)) + (0.5*(abs_e-abs_l)/(abs_e+abs_l))
              
        #DLL discriminator Data
        delayerr_data = 0
        
        delayerr = delayerr_pilot
        
        #2nd Order DLL
        delaynco = self.pDLLNCOOut + self.pDLLGain2*(delayerr- self.pDLLWPrevious1) + self.pDLLGain1*integtime*(delayerr+self.pDLLWPrevious1)/2.0
        self.pDLLNCOOut = delaynco
        
        self.pDLLWPrevious1 = delayerr
        
        #carrier aiding DLL */
        self.codeFreq = self.ChipRate - self.pDLLNCOOut #+ (fc - self.CenterFrequency) * self.ChipRate / 1575420000
        
        cn0_cap, pli = self._Lock_indicator_calc(self.y_data)
        
        if ( (not math.isnan(cn0_cap))  and (not math.isnan(pli)) ) :
            if ( cn0_cap <  self.CN0_min or pli < self.carrier_lock_detector_threshold ) :
                self.lock_fail_counter  += 1
            else :
                 self.lock_fail_counter = max(self.lock_fail_counter-1, 0)
        else :
            self.lock_fail_counter  += 1
        
        return self.currnsamp, self.y_pilot, self.y_data, fqyerr, fqynco, pherr, self.pPLLNCOOut, delayerr, self.pDLLNCOOut, cn0_cap, pli, self.lock_fail_counter,self.carrfreq, self.remcode_pilot
        #return y_pilot, y_data, fqyerr, self.pFLLNCOOut, pherr, phnco, delayerr, delaynco,self.previous_fc
    
    def _Lock_indicator_calc(self, y_data) :
        
        self.lock_indicator.addVal (y_data)
        return self.lock_indicator.CN0_cap(), self.lock_indicator.phase_lock_indicator()
    

    def __upsample_table(self, codeBase):
        """Upsample PRN sequence of satellite being tracked
     
        :param list codeBase: PRN sequence for complete period
        :param list samplingFreq: Desired sampling frequency
        :returns list y: Sampled PRN sequence"""
        samplingPeriod = 1/self.SampleRate
        indexArr = (np.arange(self.currnsamp)*samplingPeriod*self.ChipRate).astype(np.float32)     # Avoid floating point error due to high precision
        indexArr = (indexArr.astype(int))%self.dataCodeLength
        return codeBase[indexArr]
    
    def resetImpl(self):
        # Initialize / reset discrete-state properties
        self.pFLLWPrevious1 = 0
        self.pFLLWPrevious2 = 0
        self.pFLLNCOOut = 0
        self.pPLLWPrevious1 = 0
        self.pPLLWPrevious2 = 0
        self.pPLLNCOOut = 0
        self.pDLLWPrevious1 = 0
        self.pDLLNCOOut = 0
        
    def spectrum_plot (self, Data):
        num_samples = len(Data)
        # Compute FFT
        fft_result = np.fft.fft(Data)
        fft_freqs = np.fft.fftfreq(num_samples, d=1/self.SampleRate)
        
        # Shift the frequencies for correct ordering
        fft_values_shifted = np.fft.fftshift(fft_result)
        freqs_shifted = np.fft.fftshift(fft_freqs)
        
        # Compute Power Spectral Density (in dB)
        psd = 20 * np.log10(np.abs(fft_values_shifted) / num_samples)
        print (psd[np.argmax(psd)], np.argmax(psd))
        # Plot the Spectrum
        plt.figure(figsize=(12, 6))
        plt.plot(freqs_shifted / 1e6, psd, label="Spectrum")  # Convert freq to MHz
        plt.title("Spectrum of NavIC L1 Baseband Signal")
        plt.xlabel("Frequency (MHz)")
        plt.ylabel("Power (dB)")
        plt.grid()
        plt.legend()
        plt.show()
