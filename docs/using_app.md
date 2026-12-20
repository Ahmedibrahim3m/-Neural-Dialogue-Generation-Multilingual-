# Using the app

## Starting the app
Run `python app/app.py` from the project root after the models have been trained. The app opens in your browser at the address printed in the terminal, normally http://127.0.0.1:7860.

## Chatting
Type a message in the input box and press Submit. Choose a model from the Model dropdown. The reply appears in the output box below.

## Comparing models
Choose Compare all in the Model dropdown to see the replies of the GRU, the Transformer and mT5 side by side for the same message.

## Decoding settings
Greedy picks the most likely word at each step and is deterministic. Beam search keeps several candidate replies and picks the best, which is slower but often more coherent. Sampling uses temperature and top-p to make replies more varied; a higher temperature gives more diverse but less reliable replies.

## Giving feedback
After a reply, click Good or Bad. Your rating is appended to results/feedback.csv together with the message, model and reply.

## Asking for help
Open the Help tab and ask a question about the app in English or Arabic. The help assistant answers only from this documentation and says so when it cannot find an answer.
