# UrbanPulse AI interview practice — 40 questions and answers

## Easy round · Explain the project clearly

### 1. Tell me about UrbanPulse AI in 30 seconds.

I built an app that helps maintenance teams decide which machine to inspect first. It learns how sensors normally behave together, flags unusual changes, and estimates failure risk when historical failure data is available. The dashboard shows the evidence behind each warning.

### 2. What field does this project belong to?

It belongs to **predictive maintenance**. That means using data to spot signs of trouble while equipment is still working. Factories, utilities, and transport operators are potential users. I tested the project on simulated aircraft engines and a separate sensor replay.

### 3. What value does the app add?

It can catch something a regular alarm misses. A machine’s temperature and vibration can each look fine, yet their combination can be unusual. The app tells an engineer which machine changed, when it changed, and which readings deserve attention.

### 4. Who would use the dashboard, and what decision would they make?

A maintenance supervisor could use it at the start of a shift. If the team has time to inspect two machines out of a hundred, the supervisor can review the highest-risk units and their sensor histories before assigning work.

### 5. What is a sensor, and which sensors did you use?

A sensor measures something physical. A thermometer measures temperature, for example. My synthetic replay uses four readings: temperature, vibration, electrical power, and pressure. The engine benchmark has 21 sensor channels.

### 6. Give me one example where your app found something interesting.

In the synthetic replay, temperature and vibration usually rose together. At cycle 129 on unit DEMO-001, temperature was 64.26 °C and vibration was 2.076 mm/s. Both were inside their usual ranges, but vibration was unusually low for that temperature. The joint detector raised an alert.

### 7. What does an anomaly alert tell an engineer?

It says, “This machine is behaving differently from its reference pattern.” The engineer can check the sensor, the operating conditions, and the equipment. A change in workload or a faulty sensor can also explain an alert.

### 8. What does “remaining useful life” mean?

It means how much operating time a machine is estimated to have before reaching the end of its useful life. This benchmark measures life in operating cycles. An estimate of 30 cycles gives a maintenance planner a rough window for inspection.

### 9. How is a forecast different from a failure prediction?

A forecast answers, “What sensor value do I expect next?” A failure prediction answers, “How likely is this machine to fail within a chosen window?” The first predicts a measurement. The second estimates the chance of an event.

### 10. If I gave you one minute to demonstrate the project, what would you show?

I’d open **Collective anomalies**, select the synthetic replay, and show DEMO-001. The joint score crosses the alert line while the individual score stays low. Then I’d show the temperature–vibration correlation changing from about **+0.99 to −0.99**. That one screen explains why I built the app.

## Medium round · Explain how you built and tested it

### 11. Why did you use two datasets?

They answer different questions. NASA C-MAPSS FD001 provides engine degradation histories and remaining-life targets, so I can evaluate failure risk and remaining life. The synthetic replay lets me change one known sensor relationship and measure whether the detector catches it.

### 12. Walk me through what happens when I upload a file.

The app accepts CSV or JSON, identifies the equipment and time columns, orders readings within each machine, handles duplicates, and reports data-quality issues. The user can preview the cleaned data and start a background training job.

### 13. How did you handle a missing sensor reading?

I can carry forward the previous reading from the same machine and mark that value as imputed. For example, if the 10:05 temperature is missing, the 10:00 reading can provide an input. When I evaluate a forecast for 10:05, I count it only if an actual measurement exists.

### 14. What information did you give the models beyond the current sensor values?

I added previous readings, rolling averages, rolling variability, rates of change, and recent correlations. A temperature of 65 °C means something different if it has been steady for an hour than if it has just risen rapidly.

### 15. How did you teach a model what “failure soon” means?

I chose a future window, with 20 operating cycles as the default. For an engine with known remaining life, a reading taken 12 cycles before failure is a positive example. A reading taken 60 cycles before failure is a negative example for that window.

### 16. What can the app do if a company has sensor readings but no failure records?

It can learn sensor patterns, forecast future readings, and flag unusual behavior. Failure probability and remaining-life estimates require suitable labels, so the app leaves those fields empty for an unlabelled dataset.

### 17. What technologies did you use, and how do they fit together?

React and TypeScript power the dashboard. FastAPI receives requests and runs inference. Python libraries including scikit-learn, XGBoost, and PyTorch train the models. SQLite stores information such as datasets, training jobs, and alert acknowledgements.

### 18. What is a baseline, and which one did you use for forecasting?

A baseline is a simple method that a more complex model should improve on. I used **persistence**, which predicts that the next reading will equal the latest reading. If a neural network struggles to beat that, its extra complexity is hard to justify.

### 19. Which model performed best?

It depended on the task. On FD001, validation selected a **random forest** for near-term failure risk and a **GRU** for forecasting and remaining life. A GRU is a neural network that learns from a sequence of readings.

### 20. How accurate was your remaining-life estimate?

On 100 held-out engine endpoints, the selected GRU had a **mean absolute error of 21.14 cycles**. In plain language, the average size of its error was about 21 cycles. An individual engine’s error could be larger or smaller.

### 21. How well did the failure classifier work?

Of the 100 test engines, 16 were within 20 cycles of failure. The model caught **14 of those 16**, missed two, and raised three false alarms. That gives **87.5% recall** and **82.4% precision**. Recall tells me how many urgent engines I caught. Precision tells me how often an alert was correct.

### 22. How do you explain a prediction to someone who doesn’t know machine learning?

I show which readings pushed the model’s risk score up or down relative to its reference. SHAP calculates those contributions. An engineer can use the explanation to decide which sensor histories to investigate first.

### 23. What does the what-if feature do?

It lets me change one sensor value temporarily and recalculate the estimate. For example, I can ask how the model responds to a higher pressure reading while the other inputs stay fixed. It’s a way to explore the model’s sensitivity.

### 24. What happens if retraining fails while people are using the dashboard?

The previous model stays active. The training job writes a separate version, and the app switches to it only after fitting and scoring succeed. The dashboard shows the job’s failure status so the user can investigate and retry.

### 25. How did you verify that the dashboard was actually connected to trained models?

I tested the workflow from upload through training to a prediction returned by the API. I also checked the seven dashboard pages in a browser, including report downloads and what-if calculations. The project passed **24 automated tests**, and the Linux container served predictions from the packaged models.

## Hard round · Defend your decisions

### 26. Why would a random row split give you misleading results?

Adjacent readings from the same engine are very similar. A random split could put cycle 100 in training and cycle 101 in testing, making the task artificially easy. I separated whole engines for FD001 and built features from information available at each prediction time.

### 27. Why did you need training, validation, calibration, and test data?

Each group had a separate job. I used **70 engines to fit** models, **15 to compare** candidates and choose decision thresholds, and **15 to calibrate** probabilities and uncertainty. The official **100 test engines** provided the final independent evaluation.

### 28. How does the collective anomaly score actually work?

I learn how healthy sensor channels vary together using a covariance estimate. I measure how unusual each new combination is with Mahalanobis distance, smooth the squared distances over the latest five readings, and scale the result by a cutoff learned from calibration data. A normalized score of **1** reaches the alert threshold.

### 29. How did you decide which readings counted as healthy?

The synthetic experiment has explicitly defined healthy reference units. For FD001, I used the first 40 readings of each training engine as an approximation of early normal operation. That assumption matters because NASA provides end-of-life information, while the exact cycle when degradation begins is unknown.

### 30. Did the app trigger the alert simply because a correlation turned negative?

The alert came from the combined sensor readings moving far enough from their learned healthy pattern. The correlation table helps explain the alert afterward. For DEMO-001, it shows an engineer that temperature and vibration began moving in opposite directions.

### 31. Why didn’t you use accuracy as your main classification metric?

On this test set, predicting “no near-term failure” for every engine would give **84% accuracy** and miss all 16 urgent engines. I compared candidates using validation average precision and chose a decision threshold using F2, which places more weight on catching failures while still accounting for false alarms.

### 32. Is the dashboard’s “high risk” label the same as the classifier’s alert threshold?

They serve different decisions. The selected classifier flagged probabilities at about **23.2%** because that cutoff performed well on validation. The dashboard’s descriptive **High** band starts at **50%**. An engine can therefore cross the investigation threshold while its displayed risk band is still Moderate.

### 33. XGBoost had a higher F1 score on the final test set. Why did you keep the random forest?

I chose the random forest using the validation data before looking at the final test results. Switching winners afterward would use the test set to make a design decision. I reported XGBoost’s stronger test F1 and kept the original selection so the evaluation stayed independent.

### 34. How did you produce the uncertainty interval around a forecast?

I measured forecast errors on the separate calibration data and used those errors to build a band for each sensor and horizon. That lets a noisier sensor have a wider band. I then checked how often the bands contained the actual test readings. Coverage can change when operating conditions change.

### 35. The NASA test engines stop recording before failure. How could you evaluate remaining life?

NASA supplies the remaining-life value at each test engine’s final recorded cycle. I compared the model’s prediction at that cycle with the supplied value. For a customer upload that simply ends, the end of the file alone gives me no evidence that the machine failed.

### 36. What did your collective detector gain, and what did it cost?

In the held-out synthetic replay, it detected **all three injected events**. The individual three-standard-deviation limits detected zero. The collective detector also flagged **12 of 591 normal readings**, a **2.03% false-alarm rate**. Those extra flags are the trade-off an operator would have to evaluate.

### 37. Can you claim that UrbanPulse predicts equipment failure 58 cycles early?

The **58 cycles** measure the average time from the first alert to a predefined **synthetic inspection marker**. The replay contains injected sensor changes and no observed equipment failures. Measuring actual warning time before failure would require field records with confirmed failure dates.

### 38. If SHAP ranks vibration first, what can you conclude?

I can say vibration strongly influenced that model output relative to its reference. In this app, SHAP explains the classifier’s score before the separate probability-calibration step. Finding the physical cause of a problem still requires sensor checks, maintenance history, and engineering judgment.

### 39. Could a healthy change in operating conditions trigger a warning?

Yes. A pump switching to a heavier workload could behave differently from the equipment used to train the model. I’d compare the alert with the operating mode, recent sensor changes, and maintenance records. Repeated alerts during an approved operating mode would be a reason to reassess the healthy reference.

### 40. If a factory offered you a pilot tomorrow, how would you prove the project adds value?

I’d start with one equipment type and run UrbanPulse alongside the factory’s existing alarms. I’d agree with the maintenance team on three measures in advance: **confirmed faults caught, useful warning time, and unnecessary inspections per week**. I’d also record what technicians did with each alert. That would show whether the app helps people make better maintenance decisions in practice.
