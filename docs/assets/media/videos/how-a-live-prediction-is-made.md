# How a live prediction is made

You are at the stop. Your bus is somewhere up the road.

## A position arrives

The bus reports where it is.

## Find it on the route

StopTimes finds it on its route. Now it knows which stops are ahead.

## Work out what is going on

It looks at the bus's recent positions too.

## What it asks

How late is it now? How long does the road ahead usually take?

## Predict

The model gives a time for each stop ahead.

If the last position is too old, it says nothing.

## Check

Today these times are used to test models, against the real arrivals.

## Follow the bus

Read the live features guide to train your own.
