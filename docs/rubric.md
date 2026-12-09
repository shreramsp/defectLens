# Course rubric (verbatim from the assignment)

PROJECT REPORT SUBMISSION (Group assignment)

Please submit all artifacts as i mentioned in the proposal. Provide GitHub url both in submission and important spreadsheet.

PROJECT SUBMISSION RUBRICS :

Final project submission. group assignment. This should be related to SOTA in various ML topics covered like LLM, agents, unsupervised, supervised, llm, nlp, mlops, activelearning, tabular sota, timeseries sota, anomaly detection sota etc.,..
There should be a streamlit or huggingfaces or gradio or mobile app or web app demo of the project - a proper project scenario and demo must be provided.

follow all guidelines and submit the github directory url. (it should have read.me file with details, your presentation deck, your presentation video and any other artifacts of the project).
a) Submit a 15 minute project demo presentation video (you can record it using zoom) in github - all team members should present and also showcase what each team member contributed to (there can be overlap).
explain the purpose, various alternatives you explored, how you did tuning of model, deployment of model, showing it works etc.,.
how did you use standard methodology like MLOps and AgentOps - specifically focus on evaluation methodology etc.,.

Look into cloud systems like amazon bedrock which provide all the mlops/llmops life cycle. Try to do something multimodal multi agent and mutli step workflows utilizing RAG and Auto Evaluation techniques.

Try to use frontier models ideally unless you are doing some ondevice application.
b) submit also the powerpoint for the project video as well
c) other deliverables :
ALL ARTIFACTS explained in this book "Machine Learning Engineering in Action" By Ben Wilson (Manning) must be provided as part of MLOps pipeline.
You can use databricks, azure, google cloud vertex ai or aws sagemaker mlops platforms or any provider for your project but ensure you have full artifacts of full ML Ops pipelines.
The end deliverables of the project are
a) All MLOps artifacts and best practices from above book relevant to your project.
Colab OR demo application with execution on git hub - aka not just colab - the actual execution summary and results in addition. The colab or app should be runnable (aka retrain and infer). Production demo of website doing inference. Production pipeline of the same using any cloud providers showing model training, eval etc.,. Proper eval dashboards (tensorboard) and other artifacts. Caution: Turnitin will be used heavily for checking. copy pasting existing colabs content available in google web search is a BIG no no. The expectation is for students to actually write the project end2end from scratch.
b) 20% of the project should show case all the visualization techniques of model metrics. (very important) - what are the core metrics for the ml model and how they fare for the model you trained. proper principles of data set split, data augmentation etc.,. should all be applied
c) colab should be very heavily documented. Also section in colab highlighting why we used what type of parameters like loss functions, activation functions, normalization, augmentation etc.,. should be present
d) you can use some ready to use libraries for your project (preferrable - rather than implementing algorithms from scratch)
f) what are the inputs, outputs, what are the key metrics to evaluate the model should be elaborated.
create a github public url of your account and paste the url in submission. make sure you can access this without login.

Title, Author(s)
Abstract: Briefly describe your problem, approach, and key results. Should be no more than 300 words.
Introduction (10%): Describe the problem you are working on, why it's important, and an overview of your results
Related Work (10%): Discuss published work that relates to your project. How is your approach similar or different from others?
Data (10%): Describe the data you are working with for your project. What type of data is it? Where did it come from? How much data are you working with? Did you have to do any preprocessing, filtering, or other special treatment to use this data in your project?
Methods (30%): Discuss your approach for solving the problems that you set up in the introduction. Why is your approach the right thing to do? Did you consider alternative approaches? You should demonstrate that you have applied ideas and skills built up during the quarter to tackling your problem of choice. It may be helpful to include figures, diagrams, or tables to describe your method or compare it with other methods.
Experiments and Results (30%): Discuss the experiments that you performed to demonstrate that your approach solves the problem. The exact experiments will vary depending on the project, but you might compare with previously published methods, perform an ablation study to determine the impact of various components of your system, experiment with different tunings or architectural choices, use visualization techniques to gain insight into how your model works, discuss common failure modes of your model, etc. You should include graphs, tables, or other figures to illustrate your experimental results.
Conclusion (5%) Summarize your key results - what have you learned? Suggest ideas for future extensions or new applications of your ideas.
Writing / Formatting (5%) Is your paper clearly written and nicely formatted?
Supplementary Material, and submitted as a separate file. Your supplementary material might include:
Source code (if your project proposed an algorithm, or code that is relevant and important for your project.).
Cool videos, interactive visualizations, demos, etc.
