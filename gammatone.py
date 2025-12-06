import numpy as np
from scipy.signal import lfilter, lfilter_zi
import math

# Constants
GFB_L = 24.7
GFB_Q = 9.265
GFB_PREFERED_GAMMA_ORDER = 4
GFB_GAINCALC_ITERATIONS = 100

def Gfb_hz2erbscale(Hz):
    """
    Implements equation (16) of [Hohmann 2002]: computes an ERBscale
    value from a frequency in Hz.
    """
    return GFB_Q * np.log(1 + Hz / (GFB_L * GFB_Q))

def Gfb_erbscale2hz(ERBscale):
    """
    Implements equation (17) of [Hohmann 2002]: computes a frequency
    in Hz from its value on the ERBscale.
    """
    return (np.exp(ERBscale / GFB_Q) - 1) * (GFB_L * GFB_Q)

def Gfb_center_frequencies(filters_per_ERBaud, lower_cutoff_frequency_hz, 
                           specified_center_frequency_hz, upper_cutoff_frequency_hz=None):
    """
    Constructs a vector of frequencies that are equidistant on the ERB scale.
    """
    if upper_cutoff_frequency_hz is None:
        upper_cutoff_frequency_hz = specified_center_frequency_hz

    lower_cutoff_frequency_erb = Gfb_hz2erbscale(lower_cutoff_frequency_hz)
    specified_center_frequency_erb = Gfb_hz2erbscale(specified_center_frequency_hz)
    upper_cutoff_frequency_erb = Gfb_hz2erbscale(upper_cutoff_frequency_hz)

    erbs_below_base_frequency = specified_center_frequency_erb - lower_cutoff_frequency_erb
    num_of_filters_below_base_freq = math.floor(erbs_below_base_frequency * filters_per_ERBaud)

    start_frequency_erb = specified_center_frequency_erb - num_of_filters_below_base_freq / filters_per_ERBaud
    
    # Create a vector of the equally distributed ERBscale center frequency values
    # Note: numpy.arange excludes the stop value, so we add a small epsilon or use linspace if we knew the count
    # But here we want steps of 1/filters_per_ERBaud
    step = 1.0 / filters_per_ERBaud
    center_frequencies_erb = np.arange(start_frequency_erb, upper_cutoff_frequency_erb + step/1000.0, step) # Adding small epsilon to include upper bound if it matches
    
    # However, the MATLAB code uses [start:step:end], which includes end if it matches.
    # Let's verify if upper_cutoff_frequency_erb is included.
    if center_frequencies_erb[-1] > upper_cutoff_frequency_erb + 1e-9:
         center_frequencies_erb = center_frequencies_erb[:-1]
         
    center_frequencies_hz = Gfb_erbscale2hz(center_frequencies_erb)
    return center_frequencies_hz

class Gfb_Filter:
    def __init__(self, sampling_rate_hz, center_frequency_hz, gamma_order=4, bandwidth_factor=1.0, 
                 attenuation_db=None, bandwidth_hz=None):
        self.type = 'Gfb_Filter'
        self.gamma_order = gamma_order
        
        if attenuation_db is not None and bandwidth_hz is not None:
             # 5 arguments case in MATLAB
             phi = np.pi * bandwidth_hz / sampling_rate_hz
             u = -attenuation_db / self.gamma_order
             p = (-2 + 2 * 10**(u/10) * np.cos(phi)) / (1 - 10**(u/10))
             lambda_val = -p/2 - np.sqrt(p*p/4 - 1)
             beta = 2 * np.pi * center_frequency_hz / sampling_rate_hz
             self.coefficient = lambda_val * np.exp(1j * beta)
        else:
            # 3 or 4 arguments case in MATLAB
            audiological_erb = (GFB_L + center_frequency_hz / GFB_Q) * bandwidth_factor
            a_gamma = (np.pi * math.factorial(2*self.gamma_order - 2) * 
                       2**-(2*self.gamma_order - 2) / 
                       math.factorial(self.gamma_order - 1)**2)
            b = audiological_erb / a_gamma
            lambda_val = np.exp(-2 * np.pi * b / sampling_rate_hz)
            beta = 2 * np.pi * center_frequency_hz / sampling_rate_hz
            self.coefficient = lambda_val * np.exp(1j * beta)

        self.normalization_factor = 2 * (1 - np.abs(self.coefficient))**self.gamma_order
        self.state = np.zeros(self.gamma_order, dtype=complex)

    def process(self, input_signal):
        factor = self.normalization_factor
        # In MATLAB: filter_state = filter_obj.state * filter_obj.coefficient;
        # This is because MATLAB's filter function with zi uses a different convention or they are doing it manually?
        # The MATLAB code uses `filter` function which implements a direct form II transposed structure by default?
        # No, `filter(b,a,x,zi)`
        # Here `b = [factor]`, `a = [1, -coefficient]`
        # The loop runs `gamma_order` times.
        
        # Let's stick to the MATLAB implementation logic:
        filter_state = self.state * self.coefficient
        
        output_signal = input_signal
        
        # We need to handle the state carefully.
        # In MATLAB: [output, zf] = filter(b, a, x, zi)
        # Here we have a cascade of 1st order filters.
        
        for i in range(self.gamma_order):
            # b = [factor], a = [1, -coefficient]
            b = np.array([factor])
            a = np.array([1, -self.coefficient])
            
            # We need to pass the state.
            # scipy.signal.lfilter(b, a, x, zi=zi) returns (y, zf)
            # The state `zi` for a 1st order filter has size max(len(a), len(b)) - 1 = 1.
            
            # The MATLAB code: [input, filter_state(i)] = filter(factor, [1, -filter_obj.coefficient], input, filter_state(i));
            # Note that filter_state(i) is a scalar in MATLAB (complex).
            # lfilter expects zi as an array.
            
            zi = np.array([filter_state[i]])
            output_signal, zf = lfilter(b, a, output_signal, zi=zi)
            filter_state[i] = zf[0]
            
            factor = 1.0 # factor is only applied to the first stage
            
        self.state = filter_state / self.coefficient
        return output_signal

class Gfb_Analyzer:
    def __init__(self, sampling_frequency_hz, lower_cutoff_frequency_hz, 
                 specified_center_frequency_hz, upper_cutoff_frequency_hz, 
                 filters_per_ERBaud, gamma_order=GFB_PREFERED_GAMMA_ORDER, bandwidth_factor=1.0):
        
        self.type = 'Gfb_Analyzer'
        self.sampling_frequency_hz = sampling_frequency_hz
        self.lower_cutoff_frequency_hz = lower_cutoff_frequency_hz
        self.specified_center_frequency_hz = specified_center_frequency_hz
        self.upper_cutoff_frequency_hz = upper_cutoff_frequency_hz
        self.filters_per_ERBaud = filters_per_ERBaud
        self.bandwidth_factor = bandwidth_factor
        self.fast = False
        
        self.center_frequencies_hz = Gfb_center_frequencies(filters_per_ERBaud, 
                                                            lower_cutoff_frequency_hz, 
                                                            specified_center_frequency_hz, 
                                                            upper_cutoff_frequency_hz)
        
        self.filters = []
        for center_frequency_hz in self.center_frequencies_hz:
            self.filters.append(Gfb_Filter(sampling_frequency_hz, center_frequency_hz, 
                                           gamma_order, bandwidth_factor))
            
    def process(self, input_signal):
        # input_signal should be 1D array
        output = np.zeros((len(self.filters), len(input_signal)), dtype=complex)
        for i, filt in enumerate(self.filters):
            output[i, :] = filt.process(input_signal)
        return output, self

    def zresponse(self, z):
        number_of_bands = len(self.center_frequencies_hz)
        z = np.atleast_1d(z)
        zresponse = np.ones((len(z), number_of_bands), dtype=complex)
        
        for band in range(number_of_bands):
            filt = self.filters[band]
            # Gfb_Filter_zresponse logic
            # zresponse = (1 - filter.coefficient ./ z) .^ -filter.gamma_order * filter.normalization_factor;
            zresponse[:, band] = (1 - filt.coefficient / z)**(-filt.gamma_order) * filt.normalization_factor
            
        return zresponse

class Gfb_Delay:
    def __init__(self, analyzer, delay_samples):
        self.type = 'Gfb_Delay'
        
        # We need a fresh analyzer to compute impulse response
        # In MATLAB: analyzer = Gfb_Analyzer_clear_state(analyzer);
        # Here we can just create a new one or reset state.
        # But creating a new one is safer to avoid side effects if we passed the reference.
        # However, we need the exact same parameters.
        # Let's assume we can just use the parameters from the passed analyzer.
        
        temp_analyzer = Gfb_Analyzer(analyzer.sampling_frequency_hz, 
                                     analyzer.lower_cutoff_frequency_hz,
                                     analyzer.specified_center_frequency_hz,
                                     analyzer.upper_cutoff_frequency_hz,
                                     analyzer.filters_per_ERBaud,
                                     analyzer.filters[0].gamma_order,
                                     analyzer.bandwidth_factor)
        
        impulse = np.zeros(delay_samples + 2)
        impulse[0] = 1
        
        impulse_response, _ = temp_analyzer.process(impulse)
        
        number_of_bands = impulse_response.shape[0]
        
        # max_indices = max(abs(impulse_response(:,1:(delay_samples+1))).');
        # In Python: np.argmax(np.abs(impulse_response[:, :delay_samples+1]), axis=1)
        max_indices = np.argmax(np.abs(impulse_response[:, :delay_samples+1]), axis=1)
        
        self.delays_samples = delay_samples - max_indices # +1 in MATLAB because 1-based indexing
        # MATLAB: delay.delays_samples = delay_samples + 1 - max_indices;
        # If max_indices is 1 (first element), delay is delay_samples.
        # Python: max_indices is 0 (first element). delay should be delay_samples.
        # So delay_samples - max_indices is correct.
        
        self.memory = np.zeros((number_of_bands, np.max(self.delays_samples)), dtype=float)
        
        slopes = np.zeros(number_of_bands, dtype=complex)
        for band in range(number_of_bands):
            band_max_index = max_indices[band]
            # slopes(band) = (impulse_response(band, band_max_index+1) - impulse_response(band, band_max_index-1));
            # In Python, indices are shifted by -1 compared to MATLAB.
            # MATLAB: band_max_index+1 is the index in the array.
            # Python: band_max_index is the index.
            # So we want index+1 and index-1.
            
            # Wait, MATLAB max returns index starting at 1.
            # If max is at index 1 (first sample), band_max_index=1.
            # Then slopes uses index 2 and 0. 0 is invalid in MATLAB?
            # The impulse response has length delay_samples + 2.
            # If delay_samples is small, we might have issues.
            # But delay_samples is usually large enough.
            
            val_plus = impulse_response[band, band_max_index + 1]
            # For minus, if band_max_index is 0, we have a problem.
            # But the impulse starts at 0. The response starts at 0.
            # The max should not be at 0 because of the delay in the filter?
            # Gammatone filters have a delay.
            
            if band_max_index > 0:
                val_minus = impulse_response[band, band_max_index - 1]
            else:
                val_minus = 0 # Should not happen ideally
                
            slopes[band] = val_plus - val_minus
            
        slopes = slopes / np.abs(slopes)
        self.phase_factors = 1j / slopes

    def process(self, input_signal):
        # input_signal: complex matrix (bands x samples)
        number_of_bands, number_of_samples = input_signal.shape
        output = np.zeros((number_of_bands, number_of_samples), dtype=float)
        
        for band in range(number_of_bands):
            delay_samp = self.delays_samples[band]
            phase_factor = self.phase_factors[band]
            
            processed_band = np.real(input_signal[band, :] * phase_factor)
            
            if delay_samp == 0:
                output[band, :] = processed_band
            else:
                # tmp_out = [delay.memory(band,1:delay.delays_samples(band)), real(input(band,:) * delay.phase_factors(band))];
                # delay.memory(band,1:delay.delays_samples(band)) = tmp_out(number_of_samples+1:length(tmp_out));
                # output(band,:) = tmp_out(1:number_of_samples);
                
                memory_part = self.memory[band, :delay_samp]
                tmp_out = np.concatenate((memory_part, processed_band))
                
                self.memory[band, :delay_samp] = tmp_out[number_of_samples:]
                output[band, :] = tmp_out[:number_of_samples]
                
        return output, self

class Gfb_Mixer:
    def __init__(self, analyzer, delay, iterations=GFB_GAINCALC_ITERATIONS):
        self.type = 'Gfb_Mixer'
        center_frequencies = analyzer.center_frequencies_hz
        number_of_bands = len(center_frequencies)
        sampling_frequency = analyzer.sampling_frequency_hz
        
        z_c = np.exp(2j * np.pi * center_frequencies / sampling_frequency)
        
        self.gains = np.ones(number_of_bands)
        
        pos_f_response = analyzer.zresponse(z_c)
        neg_f_response = analyzer.zresponse(np.conj(z_c))
        
        for band in range(number_of_bands):
            # pos_f_response(:,band) = pos_f_response(:,band) * delay.phase_factors(band) .* z_c .^ -delay.delays_samples(band);
            # Note: z_c is a vector.
            
            phase = delay.phase_factors[band]
            d = delay.delays_samples[band]
            
            pos_f_response[:, band] = pos_f_response[:, band] * phase * (z_c ** -d)
            neg_f_response[:, band] = neg_f_response[:, band] * phase * (np.conj(z_c) ** -d)
            
        f_response = (pos_f_response + np.conj(neg_f_response)) / 2
        
        for i in range(iterations):
            # selected_spectrum = f_response * mixer.gains; (Matrix multiplication)
            # f_response is (bands x bands). gains is (bands x 1).
            # MATLAB: f_response * mixer.gains
            
            selected_spectrum = np.dot(f_response, self.gains)
            
            # mixer.gains = mixer.gains ./ abs(selected_spectrum);
            self.gains = self.gains / np.abs(selected_spectrum)
            
    def process(self, input_signal):
        # input: bands x samples
        # output: 1 x samples (or just samples array)
        # MATLAB: output = mixer.gains * input; (1 x bands) * (bands x samples)
        
        return np.dot(self.gains, input_signal), self

class Gfb_Synthesizer:
    def __init__(self, analyzer, desired_delay_in_seconds):
        self.type = 'Gfb_Synthesizer'
        desired_delay_in_samples = round(desired_delay_in_seconds * analyzer.sampling_frequency_hz)
        
        if desired_delay_in_samples < 1:
            raise ValueError('delay must be at least 1/analyzer.sampling_frequency_hz')
            
        self.delay = Gfb_Delay(analyzer, desired_delay_in_samples)
        self.mixer = Gfb_Mixer(analyzer, self.delay)
        
    def process(self, input_signal):
        output, self.delay = self.delay.process(input_signal)
        output, self.mixer = self.mixer.process(output)
        return output, self


